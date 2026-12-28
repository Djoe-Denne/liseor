"""Curated EARS expressive studio dataset ingestion for Liseor-CFM v2.

Downloads selected native-English 48 kHz anechoic studio speakers from the official
Meta/Facebook `ears_dataset` GitHub release (`p001..p107.zip` + `transcripts.json` +
`speaker_statistics.json`), extracts ONLY high-value expressive recordings (`whisper`,
`loud`, `emo_anger`, `emo_fear`, `emo_pain`, `emo_distress`, `emo_sadness`,
`emo_adoration`, `emo_amusement`, `emo_serenity`, `emo_disgust`, `emo_desire`, `fast`,
`slow`, `highpitch`, `lowpitch`, plus neutral `regular` anchors), force-aligns with
English eSpeak IPA (`lang_id=1`, `ɹ` disjoint from French `ʁ`), and writes unified
`.npz` shards with calibrated ground-truth `emotion[7]` and `vocal_mode[6]` labels.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np

from .config import ARCHETYPE_NAMES, AudioConfig, EMOTION_AXES, VOCAL_MODE_AXES
from .dataset import build_shard_from_alignment
from .features import estimate_objective_vocal_modes, extract_frame_prosody
from .phonemes import FrenchG2P, PhonemeVocab, punct_to_token

EARS_RAW_BASE = "https://raw.githubusercontent.com/facebookresearch/ears_dataset/main"
EARS_RELEASE_BASE = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset"

_ARCH_IDX = {name: i for i, name in enumerate(ARCHETYPE_NAMES)}
_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}
_MODE_IDX = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}

# Ordered curated clips per speaker: balances whisper, shout/loud, tremor/fear/pain,
# warm/adoration/amusement, breathy, speed/pitch variation, and 2 clean neutral anchors.
CURATED_EARS_CLIPS: Tuple[str, ...] = (
    # Neutral anchors FIRST so per-speaker F0/RMS baselines are measured accurately!
    "sentences_01_regular",
    "rainbow_01_regular",
    # Pure whispered studio speech (ground truth `whisper` + `breathy`)
    "sentences_01_whisper",
    "sentences_03_whisper",
    "sentences_04_whisper",
    "rainbow_01_whisper",
    # Loud / shouted studio speech (ground truth `shout`)
    "sentences_05_loud",
    "sentences_06_loud",
    "rainbow_01_loud",
    # High-value acting emotions (ground truth `emotion[7]` + `tremor`/`breathy`/`gravel`)
    "emo_anger_sentences",
    "emo_fear_sentences",
    "emo_pain_sentences",
    "emo_distress_sentences",
    "emo_sadness_sentences",
    "emo_adoration_sentences",
    "emo_amusement_sentences",
    "emo_serenity_sentences",
    "emo_disgust_sentences",
    "emo_desire_sentences",
    "emo_confusion_sentences",
    "emo_relief_sentences",
    # Wide idiolect variation (pace & F0 register)
    "sentences_07_slow",
    "sentences_09_fast",
    "sentences_11_highpitch",
    "sentences_13_lowpitch",
)


def _download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Liseor-CFM/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dst)
    return dst


def fetch_ears_metadata(cache_dir: Path) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Download or load cached `transcripts.json` and `speaker_statistics.json`."""
    t_path = _download_file(f"{EARS_RAW_BASE}/transcripts.json", cache_dir / "transcripts.json", timeout=30)
    s_path = _download_file(
        f"{EARS_RAW_BASE}/speaker_statistics.json", cache_dir / "speaker_statistics.json", timeout=30
    )
    return (
        json.loads(t_path.read_text(encoding="utf-8")),
        json.loads(s_path.read_text(encoding="utf-8")),
    )


def select_ears_speakers(
    speaker_stats: Dict[str, Dict[str, Any]],
    n_speakers: int = 24,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Select balanced male/female native English speakers across diverse age bands."""
    males: List[Tuple[str, Dict[str, Any]]] = []
    females: List[Tuple[str, Dict[str, Any]]] = []
    for pid, info in sorted(speaker_stats.items()):
        lang = str(info.get("native language", "")).lower()
        if "english" not in lang:
            continue
        gender = str(info.get("gender", "")).lower()
        if gender == "female":
            females.append((pid, info))
        elif gender == "male":
            males.append((pid, info))

    # Spread selection across the full sorted list for diverse age/ethnicity/timbre coverage
    def _spread(items: List[Tuple[str, Dict[str, Any]]], k: int) -> List[Tuple[str, Dict[str, Any]]]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return items
        idx = np.linspace(0, len(items) - 1, k, dtype=int)
        return [items[i] for i in idx]

    half_f = n_speakers // 2
    half_m = n_speakers - half_f
    picked_m = _spread(males, half_m)
    picked_f = _spread(females, half_f)
    # Interleave M/F cleanly
    out: List[Tuple[str, Dict[str, Any]]] = []
    for i in range(max(len(picked_m), len(picked_f))):
        if i < len(picked_m):
            out.append(picked_m[i])
        if i < len(picked_f):
            out.append(picked_f[i])
    return out[:n_speakers]


def _ears_archetype(info: Dict[str, Any]) -> str:
    gender = str(info.get("gender", "")).lower()
    age = str(info.get("age", "")).lower()
    is_young = age.startswith("18") or age.startswith("26")
    is_old = age.startswith("56") or age.startswith("66") or age.startswith("76")
    if gender == "female":
        if is_old:
            return "female_elderly_cracked"
        return "female_young_bright" if is_young else "female_contralto_smoky"
    if is_old:
        return "male_elderly_raspy"
    return "male_young_tense" if is_young else "narrator_warm_literary"


def ears_clip_ground_truth_labels(
    clip_stem: str,
    acoustic_mode: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map an EARS clip stem + measured acoustics to exact `(emotion[7], vocal_mode[6])`."""
    emo = np.zeros(len(EMOTION_AXES), dtype=np.float32)
    mode = acoustic_mode.astype(np.float32).copy()
    stem = clip_stem.lower()

    if stem.endswith("_whisper"):
        emo[_EMO_IDX["neutral"]] = 0.65
        emo[_EMO_IDX["tense"]] = 0.35
        mode[_MODE_IDX["whisper"]] = 0.92
        mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.80)
        mode[_MODE_IDX["shout"]] = 0.0
    elif stem.endswith("_loud"):
        emo[_EMO_IDX["tense"]] = 0.55
        emo[_EMO_IDX["anger"]] = 0.35
        emo[_EMO_IDX["neutral"]] = 0.10
        mode[_MODE_IDX["shout"]] = 0.90
        mode[_MODE_IDX["whisper"]] = 0.0
    elif stem.startswith("emo_anger"):
        emo[_EMO_IDX["anger"]] = 0.85
        emo[_EMO_IDX["tense"]] = 0.15
        mode[_MODE_IDX["shout"]] = max(float(mode[_MODE_IDX["shout"]]), 0.65)
    elif stem.startswith("emo_fear"):
        emo[_EMO_IDX["fear"]] = 0.85
        emo[_EMO_IDX["tense"]] = 0.15
        mode[_MODE_IDX["tremor"]] = max(float(mode[_MODE_IDX["tremor"]]), 0.78)
        mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.68)
    elif stem.startswith("emo_pain") or stem.startswith("emo_distress"):
        emo[_EMO_IDX["sad"]] = 0.60
        emo[_EMO_IDX["fear"]] = 0.30
        emo[_EMO_IDX["tense"]] = 0.10
        mode[_MODE_IDX["tremor"]] = max(float(mode[_MODE_IDX["tremor"]]), 0.82)
        mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.70)
    elif stem.startswith("emo_sadness"):
        emo[_EMO_IDX["sad"]] = 0.85
        emo[_EMO_IDX["neutral"]] = 0.15
        mode[_MODE_IDX["tremor"]] = max(float(mode[_MODE_IDX["tremor"]]), 0.50)
        mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.50)
    elif stem.startswith(("emo_adoration", "emo_amusement", "emo_serenity", "emo_contentment", "emo_relief")):
        emo[_EMO_IDX["warm"]] = 0.85
        emo[_EMO_IDX["neutral"]] = 0.15
        if stem.startswith(("emo_adoration", "emo_relief")):
            mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.45)
    elif stem.startswith("emo_disgust"):
        emo[_EMO_IDX["ironic"]] = 0.70
        emo[_EMO_IDX["anger"]] = 0.20
        emo[_EMO_IDX["tense"]] = 0.10
    elif stem.startswith("emo_desire"):
        emo[_EMO_IDX["warm"]] = 0.60
        emo[_EMO_IDX["tense"]] = 0.30
        emo[_EMO_IDX["neutral"]] = 0.10
        mode[_MODE_IDX["breathy"]] = max(float(mode[_MODE_IDX["breathy"]]), 0.85)
    elif stem.startswith("emo_confusion"):
        emo[_EMO_IDX["tense"]] = 0.65
        emo[_EMO_IDX["fear"]] = 0.20
        emo[_EMO_IDX["neutral"]] = 0.15
    else:
        emo[_EMO_IDX["neutral"]] = 0.90
        emo[_EMO_IDX["warm"]] = 0.10

    emo /= max(float(emo.sum()), 1e-6)
    mode = np.clip(mode, 0.0, 1.0)
    mode[_MODE_IDX["normal"]] = max(0.0, 1.0 - float(mode[1:].max()))
    return emo, mode


def ingest_ears_corpus(
    out_dir: str | Path,
    *,
    n_speakers: int = 24,
    max_hours: float = 4.5,
    max_clips_per_speaker: Optional[int] = None,
    audio_cfg: Optional[AudioConfig] = None,
    audiovae_model: Optional[Any] = None,
    shared_aligner: Optional[Any] = None,
    shared_ipa_aligner: Optional[Any] = None,
    shared_spk_ext: Optional[Any] = None,
    cache_dir: Optional[str | Path] = None,
    device: str = "cpu",
    g2p_backend: str = "auto",
    val_ratio: float = 0.08,
    min_word_score: float = 0.38,
    keep_zips: bool = False,
) -> Dict[str, Any]:
    """Download, align, encode, and merge curated EARS expressive shards into `out_dir`."""
    from .align_book import (
        AlignedWord,
        MMSForcedAligner,
        Wav2Vec2IPAPhonemeAligner,
        project_word_to_phoneme_spans,
        segment_aligned_words_into_windows,
    )

    t0 = time.time()
    out_root = Path(out_dir)
    shards_dir = out_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir) if cache_dir is not None else (out_root / "_ears_cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    audio_cfg = audio_cfg or AudioConfig.audiovae_48k()
    vocab = PhonemeVocab()
    en_g2p = FrenchG2P(backend=g2p_backend, language="en-us")
    aligner = shared_aligner if shared_aligner is not None else MMSForcedAligner(device=device)
    ipa_aligner = shared_ipa_aligner if shared_ipa_aligner is not None else Wav2Vec2IPAPhonemeAligner(device=device)

    transcripts, speaker_stats = fetch_ears_metadata(cache_root)
    selected = select_ears_speakers(speaker_stats, n_speakers=n_speakers)
    print(f"[EARS] Selected {len(selected)} native-English speakers (cap={max_hours:.2f}h, target={audio_cfg.target_type})", flush=True)

    all_train: List[Dict[str, Any]] = []
    all_val: List[Dict[str, Any]] = []
    speaker_bank_entries: Dict[str, Any] = {}
    kept_sec_total = 0.0
    target_sec_total = max_hours * 3600.0
    rng = np.random.default_rng(42)

    curated_list = list(CURATED_EARS_CLIPS[:max_clips_per_speaker]) if max_clips_per_speaker else list(CURATED_EARS_CLIPS)

    for spk_i, (pid, info) in enumerate(selected):
        if kept_sec_total >= target_sec_total:
            break
        zip_path = cache_root / f"{pid}.zip"
        try:
            _download_file(f"{EARS_RELEASE_BASE}/{pid}.zip", zip_path, timeout=180)
        except Exception as exc:
            print(f"[EARS WARN] Failed to download {pid}.zip: {exc}", flush=True)
            continue

        spk_id = f"ears_{pid}"
        arch = _ears_archetype(info)
        arch_id = _ARCH_IDX.get(arch, 0)
        spk_built: List[Dict[str, Any]] = []
        spk_embs: List[np.ndarray] = []
        base_f0_hz: Optional[float] = None
        base_rms_db: Optional[float] = None

        with tempfile.TemporaryDirectory(prefix=f"ears_{pid}_") as tmp_dir:
            tmp_p = Path(tmp_dir)
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    stem_to_member: Dict[str, str] = {}
                    for nm in zf.namelist():
                        if nm.lower().endswith(".wav"):
                            stem_to_member[Path(nm).stem] = nm

                    for clip_stem in curated_list:
                        if kept_sec_total >= target_sec_total:
                            break
                        if clip_stem not in stem_to_member or clip_stem not in transcripts:
                            continue
                        text = str(transcripts[clip_stem]).strip()
                        if not text:
                            continue
                        member = stem_to_member[clip_stem]
                        wav_file = tmp_p / f"{clip_stem}.wav"
                        with zf.open(member) as src, wav_file.open("wb") as dst:
                            shutil.copyfileobj(src, dst)

                        wav_16k, _ = librosa.load(str(wav_file), sr=16_000, mono=True)
                        wav_16k = wav_16k.astype(np.float32)
                        if len(wav_16k) < 16_000 * 1.8:
                            continue
                        wav_24k = librosa.resample(wav_16k, orig_sr=16_000, target_sr=24_000).astype(np.float32)

                        # Calibrate speaker baseline from neutral `regular` clips first
                        pros_clip = extract_frame_prosody(
                            wav_24k,
                            cfg=audio_cfg,
                            speaker_f0_median_hz=base_f0_hz,
                            chapter_rms_median_db=base_rms_db,
                            sr_override=24_000,
                            hop_override=240 if audio_cfg.is_audiovae else audio_cfg.hop_length,
                        )
                        if clip_stem.endswith("_regular"):
                            if base_f0_hz is None and pros_clip.speaker_f0_median_hz > 50.0:
                                base_f0_hz = float(pros_clip.speaker_f0_median_hz)
                            act_e = pros_clip.energy_db[pros_clip.energy_db > -45.0]
                            if base_rms_db is None and act_e.size > 0:
                                base_rms_db = float(np.median(act_e))
                        eff_f0 = base_f0_hz or float(pros_clip.speaker_f0_median_hz or 140.0)
                        eff_rms = base_rms_db if base_rms_db is not None else -22.0

                        try:
                            aligned_words = aligner.align_slice(wav_16k, text, absorb_margins=True)
                        except Exception:
                            continue
                        if len(aligned_words) < 3:
                            continue

                        # Segment longer 20-35s EARS clips into clean 2-18s windows (or keep whole if <= 18s)
                        dur_s = len(wav_16k) / 16_000.0
                        if dur_s <= 18.0:
                            mean_sc = float(np.mean([w.score for w in aligned_words]))
                            win_spans = [(0, len(aligned_words))] if mean_sc >= min_word_score else []
                        else:
                            win_spans = segment_aligned_words_into_windows(
                                aligned_words,
                                min_window_s=3.5,
                                target_window_s=11.0,
                                max_window_s=17.5,
                                min_word_score=min_word_score,
                            )

                        for w_idx, (i0, i1) in enumerate(win_spans):
                            if kept_sec_total >= target_sec_total:
                                break
                            seg_words = aligned_words[i0:i1]
                            t_s = max(0.0, seg_words[0].start_s - 0.08)
                            t_e = min(dur_s, seg_words[-1].end_s + 0.08)
                            if (t_e - t_s) < 1.8 or (t_e - t_s) > 19.0:
                                continue

                            c16 = wav_16k[int(t_s * 16_000) : int(t_e * 16_000)]
                            c24 = wav_24k[int(t_s * 24_000) : int(t_e * 24_000)]
                            if float(np.mean(np.abs(c16) >= 0.995)) > 0.005:
                                continue

                            clip_text = " ".join(w.surface + w.trailing_punct for w in seg_words)
                            g2p_words = en_g2p.phonemize_words(clip_text)
                            rel_words: List[AlignedWord] = []
                            word_phones: List[Sequence[str]] = []
                            for idx_w, aw in enumerate(seg_words):
                                rel_words.append(
                                    AlignedWord(
                                        surface=aw.surface,
                                        norm=aw.norm,
                                        start_s=max(0.0, aw.start_s - t_s),
                                        end_s=max(0.02, aw.end_s - t_s),
                                        score=aw.score,
                                        trailing_punct=aw.trailing_punct,
                                    )
                                )
                                if idx_w < len(g2p_words):
                                    word_phones.append(g2p_words[idx_w].phonemes)
                                else:
                                    word_phones.append(en_g2p.phonemize_words(aw.surface)[0].phonemes if aw.surface else ("ə",))

                            aligned_tokens = ipa_aligner.align_window_phonemes(
                                clip_wav_16k=c16,
                                rel_words=rel_words,
                                word_phones=word_phones,
                                clip_wav_24k=c24,
                                chapter_rms_median_db=eff_rms,
                                sr_24k=24_000,
                            )
                            if aligned_tokens is None:
                                aligned_tokens = []
                                for rw, phs in zip(rel_words, word_phones):
                                    aligned_tokens.extend(project_word_to_phoneme_spans(rw, phs, c24, sr=24_000))
                                    pt = punct_to_token(rw.trailing_punct)
                                    if pt is not None and aligned_tokens:
                                        tew = aligned_tokens[-1]["end_s"]
                                        aligned_tokens.append({"symbol": pt, "start_s": tew, "end_s": tew})
                            if len(aligned_tokens) < 6:
                                continue

                            win_pros = extract_frame_prosody(
                                c24,
                                cfg=audio_cfg,
                                speaker_f0_median_hz=eff_f0,
                                chapter_rms_median_db=eff_rms,
                                sr_override=24_000,
                                hop_override=240 if audio_cfg.is_audiovae else audio_cfg.hop_length,
                            )
                            ac_mode = estimate_objective_vocal_modes(
                                win_pros, cfg=audio_cfg, chapter_rms_median_db=eff_rms
                            )
                            gt_emo, gt_mode = ears_clip_ground_truth_labels(clip_stem, ac_mode)

                            clip_spk = shared_spk_ext.extract(c16) if shared_spk_ext is not None else None
                            if clip_spk is not None:
                                spk_embs.append(clip_spk)

                            latent_arr = (
                                audiovae_model.encode_16k(c16)
                                if (audio_cfg.is_audiovae and audiovae_model is not None)
                                else None
                            )
                            clip_id = f"ears_{pid}_{clip_stem}_w{w_idx:02d}"
                            try:
                                meta = build_shard_from_alignment(
                                    clip_id,
                                    aligned_tokens,
                                    shards_dir / f"{clip_id}.npz",
                                    speaker_id=spk_id,
                                    archetype_id=arch_id,
                                    segment_kind_id=1,  # dialogue/acting
                                    lang_id=1,          # en
                                    speaker_emb=clip_spk,
                                    emotion_vec=gt_emo,
                                    vocal_mode_override=gt_mode,
                                    speaker_f0_median_hz=eff_f0,
                                    chapter_rms_median_db=eff_rms,
                                    vocab=vocab,
                                    audiovae_model=audiovae_model,
                                    latent_array=latent_arr,
                                    audio_cfg=audio_cfg,
                                    wav_array=c16 if audio_cfg.is_audiovae else c24,
                                    wav_sr=16_000 if audio_cfg.is_audiovae else 24_000,
                                )
                                meta["shard"] = (Path("shards") / f"{clip_id}.npz").as_posix()
                                meta["ears_clip"] = clip_stem
                                meta["mean_align_score"] = round(float(np.mean([w.score for w in seg_words])), 3)
                                spk_built.append(meta)
                                kept_sec_total += float(meta["duration_s"])
                            except Exception:
                                continue
            except Exception as exc:
                print(f"[EARS WARN] Error extracting {pid}.zip: {exc}", flush=True)
            finally:
                if not keep_zips:
                    zip_path.unlink(missing_ok=True)

        if spk_built:
            order = rng.permutation(len(spk_built))
            n_val = max(1, int(round(len(spk_built) * val_ratio))) if len(spk_built) > 4 else 0
            val_set = set(order[:n_val].tolist())
            for j, item in enumerate(spk_built):
                if j in val_set:
                    all_val.append(item)
                else:
                    all_train.append(item)
            mean_emb = [0.0] * 192
            if spk_embs:
                mv = np.mean(np.stack(spk_embs, axis=0), axis=0)
                mv = mv / (float(np.linalg.norm(mv)) + 1e-8)
                mean_emb = [round(float(x), 6) for x in mv]
            speaker_bank_entries[spk_id] = {
                "archetype": arch,
                "archetype_id": arch_id,
                "lang": "en",
                "f0_median_hz": round(float(base_f0_hz or 0.0), 1),
                "kept_hours": round(sum(float(x["duration_s"]) for x in spk_built) / 3600.0, 3),
                "embedding": mean_emb,
            }
            print(
                f"[EARS {spk_i + 1}/{len(selected)}] {spk_id} ({arch}, f0={base_f0_hz or 0:.0f}Hz) -> "
                f"{len(spk_built)} shards | cum={kept_sec_total / 60:.1f}m",
                flush=True,
            )

    return {
        "num_ears_speakers": len(speaker_bank_entries),
        "ears_train_shards": len(all_train),
        "ears_val_shards": len(all_val),
        "ears_kept_hours": round(kept_sec_total / 3600.0, 3),
        "elapsed_s": round(time.time() - t0, 1),
        "_train_items": all_train,
        "_val_items": all_val,
        "_speaker_bank_entries": speaker_bank_entries,
    }
