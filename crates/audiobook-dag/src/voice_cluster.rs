//! Layer B (0 LLM) — Pure-Rust `ECAPA-TDNN` audio voice fingerprinting & clustering
//! over the English audiobook.
//!
//! Loads ONLY the `speaker_encoder.*` tensors (~45 MB) via mmap from `Qwen3-TTS-12Hz-1.7B-Base`
//! (never loading the 3.8 GB Talker weights), computes a narrator voice centroid from pure
//! narration spans, extracts embeddings for dialogue utterances, and clusters acted voices
//! to cross-check `G_text` speaker attributions.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use qwen3_tts::audio::{resample_to_24k, AudioBuffer};
use qwen3_tts::models::speaker::SpeakerEncoder;
use qwen3_tts::ParsedModelConfig;

use crate::schema::{AudioVoiceCluster, DeliveryNode};

/// Standalone lightweight `ECAPA-TDNN` voice embedder (~45 MB mmap from `1.7B-Base`).
pub struct VoiceFingerprintEngine {
    encoder: SpeakerEncoder,
}

impl VoiceFingerprintEngine {
    /// Load only `speaker_encoder.*` from a `Qwen3-TTS-*-Base` model directory.
    pub fn load(base_model_dir: &Path, device_spec: &str) -> Result<Self> {
        let device = parse_device(device_spec)?;
        let config_path = base_model_dir.join("config.json");
        let parsed = ParsedModelConfig::from_file(&config_path)
            .with_context(|| format!("Failed to parse {}", config_path.display()))?;
        let se_cfg = parsed.speaker_encoder_config.ok_or_else(|| {
            anyhow::anyhow!(
                "{} does not define speaker_encoder_config (use a Qwen3-TTS Base directory)",
                config_path.display()
            )
        })?;

        let weights_path = base_model_dir.join("model.safetensors");
        // SAFETY: Read-only mmap of model safetensors; only `speaker_encoder.*` keys are materialized.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                DType::F32,
                &device,
            )
            .with_context(|| format!("Failed to mmap {}", weights_path.display()))?
        };
        let encoder = SpeakerEncoder::new(se_cfg.clone(), vb.pp("speaker_encoder"))
            .context("Failed to load ECAPA-TDNN speaker_encoder")?;

        tracing::info!(
            "Loaded standalone ECAPA-TDNN speaker encoder (enc_dim={}) on {:?}",
            se_cfg.enc_dim,
            device
        );
        Ok(Self { encoder })
    }

    /// Extract an L2-normalized speaker embedding from a mono PCM slice.
    pub fn embed_slice(&self, samples: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        let raw_buf = AudioBuffer::new(samples.to_vec(), sample_rate);
        let buf_24k = if sample_rate != 24_000 {
            resample_to_24k(&raw_buf)?
        } else {
            raw_buf
        };
        let tensor = self.encoder.encode(&buf_24k)?;
        let vec: Vec<f32> = tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        Ok(l2_normalize_vec(vec))
    }
}

/// Extract narrator centroid + dialogue `ECAPA-TDNN` embeddings, run greedy cosine clustering,
/// and annotate `nodes` in place with `audio_voice_cluster` and `narrator_voice_similarity`.
pub fn cluster_dialogue_voices(
    engine: &VoiceFingerprintEngine,
    audio_samples: &[f32],
    sample_rate: u32,
    nodes: &mut [DeliveryNode],
    cosine_merge_threshold: f32,
) -> Result<Vec<AudioVoiceCluster>> {
    if audio_samples.is_empty() || sample_rate == 0 {
        return Ok(Vec::new());
    }

    // 1. Build narrator voice centroid from up to 10 clean narration nodes (>= 2.5s each).
    let mut narr_vecs: Vec<Vec<f32>> = Vec::new();
    for node in nodes.iter() {
        if node.segment_kind != audiobook_tts::SegmentKind::Narration {
            continue;
        }
        let Some(ref pros) = node.prosody else {
            continue;
        };
        if pros.duration_ms < 2_500 {
            continue;
        }
        if let Some(slice) = slice_ms(audio_samples, sample_rate, pros.start_ms, pros.end_ms) {
            if let Ok(v) = engine.embed_slice(slice, sample_rate) {
                narr_vecs.push(v);
                if narr_vecs.len() >= 10 {
                    break;
                }
            }
        }
    }
    let narrator_centroid = average_unit_vectors(&narr_vecs);

    // 2. Embed every dialogue node (avoiding duplicate embedding for split sub-atoms sharing
    //    the exact same source audio span by caching `(start_ms, end_ms)`).
    let mut span_cache: BTreeMap<(u64, u64), Vec<f32>> = BTreeMap::new();
    let mut dialogue_items: Vec<(usize, Vec<f32>, f32)> = Vec::new();

    for node in nodes.iter_mut() {
        if node.segment_kind != audiobook_tts::SegmentKind::Dialogue {
            continue;
        }
        let Some(ref pros) = node.prosody else {
            continue;
        };
        // Skip ultra-short fragments (< 500 ms) where ECAPA stats are noisy.
        if pros.duration_ms < 500 {
            continue;
        }
        let key = (pros.start_ms, pros.end_ms);
        let emb = if let Some(cached) = span_cache.get(&key) {
            cached.clone()
        } else if let Some(slice) = slice_ms(audio_samples, sample_rate, pros.start_ms, pros.end_ms)
        {
            match engine.embed_slice(slice, sample_rate) {
                Ok(v) => {
                    span_cache.insert(key, v.clone());
                    v
                }
                Err(_) => continue,
            }
        } else {
            continue;
        };

        let narr_sim = narrator_centroid
            .as_ref()
            .map(|c| cosine_sim(c, &emb))
            .unwrap_or(0.0);
        node.narrator_voice_similarity = Some(narr_sim);
        dialogue_items.push((node.node_id, emb, narr_sim));
    }

    if dialogue_items.is_empty() {
        return Ok(Vec::new());
    }

    // 3. Online centroid cosine clustering over acted dialogue voice embeddings.
    let mut cluster_centroids: Vec<Vec<f32>> = Vec::new();
    let mut cluster_members: Vec<Vec<(usize, Vec<f32>, f32)>> = Vec::new();

    for (node_id, emb, narr_sim) in dialogue_items {
        let mut best_cluster: Option<(usize, f32)> = None;
        for (cid, centroid) in cluster_centroids.iter().enumerate() {
            let sim = cosine_sim(centroid, &emb);
            if sim >= cosine_merge_threshold
                && best_cluster.is_none_or(|(_, best_sim)| sim > best_sim)
            {
                best_cluster = Some((cid, sim));
            }
        }

        let cid = if let Some((cid, _)) = best_cluster {
            cluster_members[cid].push((node_id, emb, narr_sim));
            let vecs: Vec<Vec<f32>> = cluster_members[cid]
                .iter()
                .map(|(_, v, _)| v.clone())
                .collect();
            if let Some(updated) = average_unit_vectors(&vecs) {
                cluster_centroids[cid] = updated;
            }
            cid
        } else {
            let cid = cluster_centroids.len();
            cluster_centroids.push(emb.clone());
            cluster_members.push(vec![(node_id, emb, narr_sim)]);
            cid
        };

        if let Some(node) = nodes.iter_mut().find(|n| n.node_id == node_id) {
            node.audio_voice_cluster = Some(cid);
        }
    }

    // 4. Build cluster summaries with dominant text speaker cross-check.
    let mut clusters = Vec::with_capacity(cluster_members.len());
    for (cid, members) in cluster_members.into_iter().enumerate() {
        let node_ids: Vec<usize> = members.iter().map(|(id, _, _)| *id).collect();
        let mean_narr_sim =
            members.iter().map(|(_, _, s)| *s).sum::<f32>() / members.len().max(1) as f32;

        let mut speaker_votes: BTreeMap<&str, usize> = BTreeMap::new();
        for &nid in &node_ids {
            if let Some(n) = nodes.iter().find(|x| x.node_id == nid) {
                *speaker_votes.entry(n.speaker_id.as_str()).or_insert(0) += 1;
            }
        }
        let dominant_text_speaker = speaker_votes
            .into_iter()
            .max_by_key(|(_, cnt)| *cnt)
            .map(|(s, _)| s.to_string());

        clusters.push(AudioVoiceCluster {
            cluster_id: cid,
            node_ids,
            mean_narrator_similarity: mean_narr_sim,
            dominant_text_speaker,
        });
    }

    Ok(clusters)
}

fn slice_ms(samples: &[f32], sr: u32, start_ms: u64, end_ms: u64) -> Option<&[f32]> {
    let s0 = ((start_ms * sr as u64) / 1000) as usize;
    let s1 = ((end_ms * sr as u64) / 1000) as usize;
    let s0 = s0.min(samples.len());
    let s1 = s1.clamp(s0, samples.len());
    if s1 > s0 + (sr as usize / 10) {
        Some(&samples[s0..s1])
    } else {
        None
    }
}

fn l2_normalize_vec(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

fn average_unit_vectors(vecs: &[Vec<f32>]) -> Option<Vec<f32>> {
    let first = vecs.first()?;
    let mut acc = vec![0.0_f32; first.len()];
    for v in vecs {
        for (a, &b) in acc.iter_mut().zip(v.iter()) {
            *a += b;
        }
    }
    Some(l2_normalize_vec(acc))
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn parse_device(spec: &str) -> Result<Device> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "cuda:0" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(0)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!(
                    "CUDA requested but audiobook-dag was compiled without `cuda` feature"
                )
            }
        }
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(dev) = Device::new_cuda(0) {
                    return Ok(dev);
                }
            }
            Ok(Device::Cpu)
        }
        other => anyhow::bail!("Unsupported device specifier '{other}' (use auto, cuda, cpu)"),
    }
}
