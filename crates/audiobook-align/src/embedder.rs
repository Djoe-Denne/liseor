//! Pure-Rust Candle multilingual sentence embedder supporting both:
//! - `sentence-transformers/LaBSE` (`BertModel` + `[CLS]` pooling + `2_Dense` Linear+Tanh + L2)
//! - `intfloat/multilingual-e5-*` / `BAAI/bge-m3` (`XLMRobertaModel` + mean pooling + L2)

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{linear, Linear, VarBuilder};
use candle_transformers::models::{bert, xlm_roberta};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

enum EncoderBackend {
    LaBseBert {
        bert: bert::BertModel,
        dense: Option<Linear>,
        use_cls: bool,
    },
    XlmRoberta {
        model: xlm_roberta::XLMRobertaModel,
        prefix: String,
    },
}

/// Multilingual dense sentence encoder running in pure Rust (Candle CUDA or CPU).
pub struct MultilingualEmbedder {
    backend: EncoderBackend,
    tokenizer: Tokenizer,
    device: Device,
    pad_token_id: u32,
    dim: usize,
    batch_size: usize,
}

impl MultilingualEmbedder {
    /// Load a local HuggingFace sentence-transformer directory (`config.json`, `model.safetensors`,
    /// `tokenizer.json`, and optional `2_Dense/model.safetensors`).
    pub fn load(model_dir: &Path, device_spec: &str) -> Result<Self> {
        let device = parse_device(device_spec)?;
        let config_path = model_dir.join("config.json");
        let config_raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;
        let config_val: serde_json::Value = serde_json::from_str(&config_raw)?;
        let model_type = config_val
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("bert")
            .to_ascii_lowercase();

        let tok_path = model_dir.join("tokenizer.json");
        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", tok_path.display()))?;
        let pad_token_id = config_val
            .get("pad_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;

        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id: pad_token_id,
            ..PaddingParams::default()
        }));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 256,
                ..TruncationParams::default()
            }))
            .map_err(|e| anyhow::anyhow!("Failed to configure tokenizer truncation: {e}"))?;

        let weights_path = model_dir.join("model.safetensors");
        // SAFETY: Memory-mapped read-only safetensors weights owned by process during load.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                DType::F32,
                &device,
            )
            .with_context(|| format!("Failed to load {}", weights_path.display()))?
        };

        let (backend, dim) = if model_type == "xlm-roberta" {
            let cfg: xlm_roberta::Config = serde_json::from_str(&config_raw)
                .context("Failed to parse XLM-RoBERTa config.json")?;
            let dim = cfg.hidden_size;
            let model = xlm_roberta::XLMRobertaModel::new(&cfg, vb)
                .context("Failed to initialize XLMRobertaModel")?;
            let is_e5 = model_dir
                .to_string_lossy()
                .to_ascii_lowercase()
                .contains("e5");
            let prefix = if is_e5 {
                "query: ".to_string()
            } else {
                String::new()
            };
            (EncoderBackend::XlmRoberta { model, prefix }, dim)
        } else {
            let cfg: bert::Config =
                serde_json::from_str(&config_raw).context("Failed to parse BERT config.json")?;
            let dim = cfg.hidden_size;
            let bert_model =
                bert::BertModel::load(vb, &cfg).context("Failed to initialize BertModel")?;

            // Optional Sentence-Transformers `2_Dense` projection (used by LaBSE: Linear + Tanh)
            let dense_weights_path = model_dir.join("2_Dense").join("model.safetensors");
            let dense = if dense_weights_path.exists() {
                let dense_vb = unsafe {
                    VarBuilder::from_mmaped_safetensors(
                        std::slice::from_ref(&dense_weights_path),
                        DType::F32,
                        &device,
                    )
                    .with_context(|| format!("Failed to load {}", dense_weights_path.display()))?
                };
                Some(
                    linear(dim, dim, dense_vb.pp("linear"))
                        .context("Failed to load 2_Dense/model.safetensors linear head")?,
                )
            } else {
                None
            };

            let pooling_cfg_path = model_dir.join("1_Pooling").join("config.json");
            let use_cls = if pooling_cfg_path.exists() {
                let p_raw = std::fs::read_to_string(&pooling_cfg_path)?;
                let p_val: serde_json::Value = serde_json::from_str(&p_raw)?;
                p_val
                    .get("pooling_mode_cls_token")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(dense.is_some())
            } else {
                dense.is_some()
            };

            (
                EncoderBackend::LaBseBert {
                    bert: bert_model,
                    dense,
                    use_cls,
                },
                dim,
            )
        };

        tracing::info!(
            "Loaded multilingual embedder ({model_type}, dim={dim}) on {:?} from {}",
            device,
            model_dir.display()
        );

        Ok(Self {
            backend,
            tokenizer,
            device,
            pad_token_id,
            dim,
            batch_size: 32,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Encode a batch of texts into L2-normalized `Vec<Vec<f32>>` unit vectors.
    pub fn encode(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut all_embeddings = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.batch_size) {
            let prepared: Vec<String> = match &self.backend {
                EncoderBackend::XlmRoberta { prefix, .. } if !prefix.is_empty() => {
                    chunk.iter().map(|t| format!("{prefix}{t}")).collect()
                }
                _ => chunk.to_vec(),
            };

            let encodings = self
                .tokenizer
                .encode_batch(prepared, true)
                .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?;

            let bsz = encodings.len();
            let seq_len = encodings.iter().map(|e| e.len()).max().unwrap_or(1);

            let mut ids_flat = Vec::with_capacity(bsz * seq_len);
            let mut mask_flat = Vec::with_capacity(bsz * seq_len);
            let mut type_flat = Vec::with_capacity(bsz * seq_len);

            for enc in &encodings {
                let ids = enc.get_ids();
                let mask = enc.get_attention_mask();
                let types = enc.get_type_ids();
                for j in 0..seq_len {
                    ids_flat.push(ids.get(j).copied().unwrap_or(self.pad_token_id));
                    mask_flat.push(mask.get(j).copied().unwrap_or(0));
                    type_flat.push(types.get(j).copied().unwrap_or(0));
                }
            }

            let input_ids = Tensor::from_vec(ids_flat, (bsz, seq_len), &self.device)?;
            let attention_mask = Tensor::from_vec(mask_flat, (bsz, seq_len), &self.device)?;
            let token_type_ids = Tensor::from_vec(type_flat, (bsz, seq_len), &self.device)?;

            let pooled = match &self.backend {
                EncoderBackend::LaBseBert {
                    bert,
                    dense,
                    use_cls,
                } => {
                    let hidden =
                        bert.forward(&input_ids, &token_type_ids, Some(&attention_mask))?;
                    let mut rep = if *use_cls {
                        hidden.i((.., 0, ..))?.contiguous()?
                    } else {
                        mean_pool(&hidden, &attention_mask)?
                    };
                    if let Some(proj) = dense {
                        rep = proj.forward(&rep)?.tanh()?;
                    }
                    rep
                }
                EncoderBackend::XlmRoberta { model, .. } => {
                    let hidden = model.forward(
                        &input_ids,
                        &attention_mask,
                        &token_type_ids,
                        None,
                        None,
                        None,
                    )?;
                    mean_pool(&hidden, &attention_mask)?
                }
            };

            let normalized = l2_normalize(&pooled)?;
            let flat: Vec<f32> = normalized.flatten_all()?.to_vec1()?;
            for row in 0..bsz {
                let s = row * self.dim;
                all_embeddings.push(flat[s..s + self.dim].to_vec());
            }
        }

        Ok(all_embeddings)
    }
}

fn mean_pool(hidden: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
    let mask_f = attention_mask.to_dtype(DType::F32)?.unsqueeze(2)?;
    let masked = hidden.broadcast_mul(&mask_f)?;
    let sum = masked.sum(1)?;
    let counts = mask_f.sum(1)?.clamp(1e-9_f64, f64::MAX)?;
    Ok(sum.broadcast_div(&counts)?)
}

fn l2_normalize(x: &Tensor) -> Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(1)?
        .sqrt()?
        .clamp(1e-12_f64, f64::MAX)?;
    Ok(x.broadcast_div(&norm)?)
}

/// Cosine similarity between two L2-normalized vectors.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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
                    "CUDA requested but audiobook-align was compiled without `cuda` feature"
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
