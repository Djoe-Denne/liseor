"""Reverse-extraction dataset builder & PyTorch DataLoader for Liseor-CFM v2.

Supports both:
- **V2 (`audiovae_48k`)**: 64-d VoxCPM2 AudioVAE v2 continuous latents (`25 Hz / 40 ms/f`)
  paired with exact `100 Hz (10 ms)` sub-frame durations (`sum(durs) == T_25hz * 4`),
  `0 ms` `<p:*>` punctuation tokens, `>= 1` sub-frame on every speech token (H-5 fix),
  real per-window `idiolect[4]`, `segment_kinds[L]`, `lang_id`, 7-axis `emotions`, and
  6-axis `vocal_modes` (calibrated acoustic + optional EARS ground truth).
- **Legacy (`mel_24k`)**: backward-compatible 100-bin Vocos Mel shards for unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import (
    AudioConfig,
    ConditioningConfig,
    EMOTION_AXES,
    IDIOLECT_DIM,
    LANGUAGES,
    PROSODY_DIM,
    VOCAL_MODE_AXES,
)
from .features import (
    VocosMelExtractor,
    aggregate_phoneme_prosody,
    classify_pause_segment,
    compute_window_idiolect,
    estimate_objective_vocal_modes,
    extract_frame_prosody,
)
from .phonemes import PUNCT_TOKEN_SET, PhonemeVocab


def _ensure_7axis_emotion(emo: np.ndarray, L: int) -> np.ndarray:
    """Normalize `[D]` or `[L, D]` emotion array to `[L, 7]` cleanly (pads legacy 6-axis)."""
    arr = np.asarray(emo, dtype=np.float32)
    target_d = len(EMOTION_AXES)
    if arr.ndim == 1:
        if arr.shape[0] < target_d:
            arr = np.pad(arr, (0, target_d - arr.shape[0]))
        elif arr.shape[0] > target_d:
            arr = arr[:target_d]
        return np.broadcast_to(arr[None, :], (L, target_d)).copy()
    if arr.shape[1] < target_d:
        arr = np.pad(arr, ((0, 0), (0, target_d - arr.shape[1])))
    elif arr.shape[1] > target_d:
        arr = arr[:, :target_d]
    if arr.shape[0] != L:
        # Linearly resample or trim/pad if token count shifted by pause insertion
        idx = np.clip(np.round(np.linspace(0, max(0, arr.shape[0] - 1), L)).astype(np.int64), 0, max(0, arr.shape[0] - 1))
        arr = arr[idx]
    return arr.astype(np.float32, copy=True)


def build_shard_from_alignment(
    wav_path: str | Path,
    aligned_tokens: Sequence[Dict[str, Any]],
    out_npz_path: str | Path,
    *,
    speaker_id: str,
    archetype_id: int = 0,
    segment_kind_id: int = 0,
    segment_kind_ids: Optional[Sequence[int]] = None,
    lang_id: int = 0,
    speaker_emb: Optional[np.ndarray] = None,
    emotion_vec: Optional[np.ndarray] = None,
    vocal_mode_override: Optional[np.ndarray] = None,
    idiolect_vec: Optional[np.ndarray] = None,
    speaker_f0_median_hz: Optional[float] = None,
    chapter_rms_median_db: Optional[float] = None,
    vocab: Optional[PhonemeVocab] = None,
    mel_extractor: Optional[VocosMelExtractor] = None,
    audiovae_model: Optional[Any] = None,
    latent_array: Optional[np.ndarray] = None,
    audio_cfg: Optional[AudioConfig] = None,
    wav_array: Optional[np.ndarray] = None,
    wav_sr: Optional[int] = None,
    raw_wav_out_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Convert one aligned human audio clip into a compressed `.npz` training shard."""
    audio_cfg = audio_cfg or AudioConfig()
    vocab = vocab or PhonemeVocab()
    is_vae = audio_cfg.is_audiovae

    if is_vae:
        # AudioVAE encodes 16 kHz PCM into 25 Hz (40 ms/f) 64-d continuous latents.
        # Prosody runs on 24 kHz (or 16 kHz) at exact 100 Hz (10 ms sub-frames, 4 per latent).
        if wav_array is not None:
            src_sr = int(wav_sr or audio_cfg.encode_sample_rate)
            wav_src = np.asarray(wav_array, dtype=np.float32)
            wav_16k = (
                librosa.resample(wav_src, orig_sr=src_sr, target_sr=audio_cfg.encode_sample_rate).astype(np.float32)
                if src_sr != audio_cfg.encode_sample_rate
                else wav_src
            )
            wav_pros = (
                librosa.resample(wav_src, orig_sr=src_sr, target_sr=24_000).astype(np.float32)
                if src_sr != 24_000
                else wav_src
            )
        else:
            wav_16k, _ = librosa.load(str(wav_path), sr=audio_cfg.encode_sample_rate, mono=True)
            wav_16k = wav_16k.astype(np.float32)
            wav_pros = librosa.resample(wav_16k, orig_sr=audio_cfg.encode_sample_rate, target_sr=24_000).astype(np.float32)

        if latent_array is not None:
            target_feats = np.asarray(latent_array, dtype=np.float32)
        else:
            if audiovae_model is None:
                raise ValueError("audiovae_model or latent_array is required when target_type == 'audiovae_48k'")
            target_feats = audiovae_model.encode_16k(wav_16k).astype(np.float32)

        total_frames = int(target_feats.shape[0])
        fold = int(audio_cfg.subframe_fold)
        total_units = total_frames * fold  # exact 100 Hz sub-frame count
        unit_ms = audio_cfg.subframe_ms    # 10.0 ms
        pros_sr = 24_000
        pros_hop = int(round(pros_sr / audio_cfg.subframe_hz))  # 240 samples = 10 ms
        prosody = extract_frame_prosody(
            wav_pros,
            cfg=audio_cfg,
            speaker_f0_median_hz=speaker_f0_median_hz,
            chapter_rms_median_db=chapter_rms_median_db,
            sr_override=pros_sr,
            hop_override=pros_hop,
        )
        wav_for_rms = wav_pros
        rms_hop = pros_hop
        rms_sr = pros_sr
        punct_unit_dur = 0  # V2: `<p:*>` occupies 0 ms on the acoustic timeline!
        min_lead_gap = 3
        min_int_gap = 7
    else:
        mel_extractor = mel_extractor or VocosMelExtractor(audio_cfg)
        if wav_array is not None:
            wav = np.asarray(wav_array, dtype=np.float32)
        else:
            wav, _ = librosa.load(str(wav_path), sr=audio_cfg.sample_rate, mono=True)
            wav = wav.astype(np.float32)
        raw_mel = mel_extractor.extract(wav)
        target_feats = mel_extractor.normalize(raw_mel)
        total_frames = int(target_feats.shape[0])
        prosody = extract_frame_prosody(
            wav,
            cfg=audio_cfg,
            speaker_f0_median_hz=speaker_f0_median_hz,
            chapter_rms_median_db=chapter_rms_median_db,
        )
        if len(prosody.f0_rel_st) != total_frames:
            T = min(len(prosody.f0_rel_st), total_frames)
            target_feats = target_feats[:T]
            total_frames = T
        total_units = total_frames
        unit_ms = audio_cfg.frame_ms
        wav_for_rms = wav
        rms_hop = audio_cfg.hop_length
        rms_sr = audio_cfg.sample_rate
        punct_unit_dur = 1
        min_lead_gap = 3
        min_int_gap = 7

    token_ids: List[int] = []
    durations: List[int] = []
    token_seg_kinds: List[int] = []
    token_mid_times_s: List[float] = []
    cursor = 0
    quiet_db_thresh = max(-34.0, (chapter_rms_median_db if chapter_rms_median_db is not None else -20.0) - 13.0)

    def _seg_rms_db(u0: int, u1: int) -> float:
        seg = wav_for_rms[u0 * rms_hop : u1 * rms_hop]
        if seg.size == 0:
            return -80.0
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        return 20.0 * float(np.log10(rms + 1e-12))

    def _ms_to_u(ms: float, min_u: int = 0) -> int:
        return max(min_u, int(round(ms / unit_ms)))

    def _borrow_one_unit() -> bool:
        """H-5 fix: borrow 1 unit from the longest preceding speech/pause token with dur > 1."""
        best_i = -1
        best_d = 1
        for i in range(len(durations) - 1, -1, -1):
            if durations[i] > best_d:
                best_d = durations[i]
                best_i = i
        if best_i >= 0:
            durations[best_i] -= 1
            return True
        return False

    for t_idx, tok in enumerate(aligned_tokens):
        sym = str(tok["symbol"]).strip()
        tok_seg = (
            int(tok["segment_kind_id"])
            if "segment_kind_id" in tok
            else (int(segment_kind_ids[t_idx]) if (segment_kind_ids is not None and t_idx < len(segment_kind_ids)) else int(segment_kind_id))
        )

        # Prosodic punctuation boundary markers (`<p:.>`, `<p:,>`, `<p:!>`, `<p:?>`, `<p:…>`)
        if sym in PUNCT_TOKEN_SET:
            p_id = vocab.sym_to_id.get(sym, vocab.unk_id)
            if punct_unit_dur == 0:
                token_ids.append(p_id)
                durations.append(0)
                token_seg_kinds.append(tok_seg)
                token_mid_times_s.append(cursor * unit_ms / 1000.0)
            else:
                if cursor < total_units:
                    token_ids.append(p_id)
                    durations.append(1)
                    token_seg_kinds.append(tok_seg)
                    token_mid_times_s.append((cursor + 0.5) * unit_ms / 1000.0)
                    cursor += 1
                elif _borrow_one_unit():
                    token_ids.append(p_id)
                    durations.append(1)
                    token_seg_kinds.append(tok_seg)
                    token_mid_times_s.append(max(0.0, (cursor - 0.5) * unit_ms / 1000.0))
            continue

        start_s = float(tok["start_s"])
        end_s = float(tok["end_s"])
        if end_s <= start_s:
            continue

        start_u = max(cursor, _ms_to_u(start_s * 1000.0, min_u=0))
        end_u = min(total_units, max(start_u + 1, _ms_to_u(end_s * 1000.0, min_u=1)))

        # Emit `<sil>`/`<breath>` ONLY for genuine quiet pauses.
        if start_u > cursor:
            gap_u = start_u - cursor
            is_leading = len(token_ids) == 0
            gap_db = _seg_rms_db(cursor, start_u)
            if (is_leading and gap_u >= min_lead_gap) or (gap_u >= min_int_gap and gap_db <= quiet_db_thresh):
                gap_wav = wav_for_rms[cursor * rms_hop : start_u * rms_hop]
                gap_sym = classify_pause_segment(gap_wav, sr=rms_sr)
                token_ids.append(vocab.sym_to_id[gap_sym])
                durations.append(gap_u)
                token_seg_kinds.append(tok_seg)
                token_mid_times_s.append(((cursor + start_u) * 0.5) * unit_ms / 1000.0)
            elif durations:
                # Absorb voiced micro-gap into last non-punctuation token
                target_idx = len(durations) - 1
                while target_idx > 0 and vocab.id_to_sym[token_ids[target_idx]] in PUNCT_TOKEN_SET:
                    target_idx -= 1
                durations[target_idx] += gap_u
            else:
                start_u = cursor

        if sym.lower() in ("sil", "sp", "spn", "<sil>", ""):
            seg_wav = wav_for_rms[start_u * rms_hop : end_u * rms_hop]
            sym = classify_pause_segment(seg_wav, sr=rms_sr)

        dur_u = end_u - start_u
        if dur_u <= 0:
            # H-5 fix: never assign dur=0 to a speech token near the tail
            if _borrow_one_unit():
                dur_u = 1
                end_u = total_units
            else:
                continue

        token_ids.append(vocab.sym_to_id.get(sym, vocab.unk_id))
        durations.append(dur_u)
        token_seg_kinds.append(tok_seg)
        token_mid_times_s.append(((start_u + end_u) * 0.5) * unit_ms / 1000.0)
        cursor = min(total_units, end_u)

    # Enforce exact `sum(durations) == total_units`
    cur_sum = sum(durations)
    if durations and cur_sum < total_units:
        tail_u = total_units - cur_sum
        if tail_u >= min_lead_gap and _seg_rms_db(cur_sum, total_units) <= quiet_db_thresh + 4.0:
            tail_wav = wav_for_rms[cur_sum * rms_hop :]
            tail_sym = classify_pause_segment(tail_wav, sr=rms_sr)
            token_ids.append(vocab.sym_to_id[tail_sym])
            durations.append(tail_u)
            token_seg_kinds.append(token_seg_kinds[-1])
            token_mid_times_s.append(((cur_sum + total_units) * 0.5) * unit_ms / 1000.0)
        else:
            target_idx = len(durations) - 1
            while target_idx > 0 and vocab.id_to_sym[token_ids[target_idx]] in PUNCT_TOKEN_SET:
                target_idx -= 1
            durations[target_idx] += tail_u
    elif durations and cur_sum > total_units:
        excess = cur_sum - total_units
        for i in range(len(durations) - 1, -1, -1):
            if excess <= 0:
                break
            if vocab.id_to_sym[token_ids[i]] in PUNCT_TOKEN_SET:
                continue
            can_cut = max(0, durations[i] - 1)
            cut = min(can_cut, excess)
            durations[i] -= cut
            excess -= cut

    if not token_ids:
        raise ValueError(f"No valid aligned tokens for {wav_path}")
    if sum(durations) != total_units:
        raise ValueError(f"Duration mismatch: sum={sum(durations)} vs total_units={total_units} for {wav_path}")

    L = len(token_ids)
    decoded_syms = vocab.decode(token_ids)
    phoneme_prosody = aggregate_phoneme_prosody(durations, prosody, cfg=audio_cfg, symbols=decoded_syms)
    auto_mode = estimate_objective_vocal_modes(
        prosody, cfg=audio_cfg, chapter_rms_median_db=chapter_rms_median_db
    )
    if vocal_mode_override is not None:
        ov = np.asarray(vocal_mode_override, dtype=np.float32)
        if ov.ndim == 1:
            mode_arr = np.broadcast_to(ov[None, :], (L, len(VOCAL_MODE_AXES))).copy()
        else:
            mode_arr = ov.astype(np.float32, copy=True)
    else:
        mode_arr = np.broadcast_to(auto_mode[None, :], (L, len(VOCAL_MODE_AXES))).copy()

    if emotion_vec is not None:
        emo = _ensure_7axis_emotion(emotion_vec, L)
    else:
        default_emo = np.zeros(len(EMOTION_AXES), dtype=np.float32)
        default_emo[0] = 1.0
        emo = np.broadcast_to(default_emo[None, :], (L, len(EMOTION_AXES))).copy()

    if idiolect_vec is not None:
        idio = np.asarray(idiolect_vec, dtype=np.float32)
    else:
        idio = compute_window_idiolect(
            decoded_syms,
            durations,
            prosody,
            unit_ms=unit_ms,
            speaker_f0_baseline_hz=speaker_f0_median_hz,
            chapter_rms_median_db=chapter_rms_median_db,
        )

    spk = (
        np.asarray(speaker_emb, dtype=np.float32)
        if speaker_emb is not None
        else np.zeros(192, dtype=np.float32)
    )

    out_path = Path(out_npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        mel=target_feats.astype(np.float16),
        token_ids=np.asarray(token_ids, dtype=np.int32),
        durations=np.asarray(durations, dtype=np.int32),
        prosody=phoneme_prosody.astype(np.float16),
        emotions=emo.astype(np.float16),
        vocal_modes=mode_arr.astype(np.float16),
        idiolect=idio.astype(np.float32),
        speaker_emb=spk.astype(np.float32),
        archetype_id=np.int32(archetype_id),
        segment_kinds=np.asarray(token_seg_kinds, dtype=np.int16),
        lang_id=np.int32(lang_id),
    )

    if raw_wav_out_path is not None and not is_vae:
        import soundfile as sf

        rw_p = Path(raw_wav_out_path)
        rw_p.parent.mkdir(parents=True, exist_ok=True)
        target_samples = total_frames * audio_cfg.hop_length
        w_trim = wav_for_rms[:target_samples]
        if w_trim.size < target_samples:
            w_trim = np.pad(w_trim, (0, target_samples - w_trim.size))
        sf.write(str(rw_p), np.clip(w_trim, -1.0, 1.0), audio_cfg.sample_rate, subtype="PCM_16")

    out_meta: Dict[str, Any] = {
        "shard": str(out_path),
        "speaker_id": speaker_id,
        "archetype_id": int(archetype_id),
        "lang": LANGUAGES[lang_id] if 0 <= lang_id < len(LANGUAGES) else "fr",
        "target_type": audio_cfg.target_type,
        "num_tokens": L,
        "num_frames": total_frames,
        "num_subframes": total_units,
        "duration_s": round(audio_cfg.frames_to_ms(total_frames) / 1000.0, 3),
    }
    if raw_wav_out_path is not None:
        out_meta["raw_wav"] = str(raw_wav_out_path)
    return out_meta


def compute_and_save_latent_stats(
    manifest_path: str | Path,
    out_json_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compute exact float64 per-channel mean & std over all shards in `manifest_path`."""
    mpath = Path(manifest_path)
    total_frames = 0
    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    with mpath.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            sref = str(item["shard"]).replace("\\", "/")
            sp = Path(sref)
            if not sp.is_absolute():
                sp = mpath.parent / sp
            with np.load(sp) as d:
                z = d["mel"].astype(np.float64)
            if sum_x is None:
                dim = int(z.shape[1])
                sum_x = np.zeros(dim, dtype=np.float64)
                sum_x2 = np.zeros(dim, dtype=np.float64)
            sum_x += z.sum(axis=0)
            sum_x2 += (z * z).sum(axis=0)
            total_frames += int(z.shape[0])

    if sum_x is None or sum_x2 is None or total_frames <= 0:
        raise ValueError(f"No frames found to compute latent stats from {manifest_path}")

    mean = sum_x / float(total_frames)
    var = np.maximum(sum_x2 / float(total_frames) - mean * mean, 0.0)
    std = np.maximum(np.sqrt(var), 0.05)
    stats = {
        "target_type": "audiovae_48k",
        "latent_dim": int(len(mean)),
        "num_frames": int(total_frames),
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }
    if out_json_path is not None:
        Path(out_json_path).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class LiseorCFMDataset(Dataset):
    """Loads pre-extracted `.npz` feature shards with cross-segment speaker sampling."""

    def __init__(
        self,
        manifest_path: str | Path,
        cond_cfg: Optional[ConditioningConfig] = None,
        audio_cfg: Optional[AudioConfig] = None,
        max_audio_frames: int = 1800,
        is_train: bool = True,
        preload_ram: bool = False,
        short_crop_prob: float = 0.25,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.cond_cfg = cond_cfg or ConditioningConfig()
        self.audio_cfg = audio_cfg or AudioConfig()
        self.max_audio_frames = max_audio_frames
        self.is_train = is_train
        self.preload_ram = preload_ram
        self.short_crop_prob = short_crop_prob
        self.subframe_fold = int(self.audio_cfg.subframe_fold) if self.audio_cfg.is_audiovae else 1

        self._latent_mean: Optional[np.ndarray] = None
        self._latent_std: Optional[np.ndarray] = None
        if self.audio_cfg.is_audiovae and self.audio_cfg.latent_mean is not None and self.audio_cfg.latent_std is not None:
            self._latent_mean = np.asarray(self.audio_cfg.latent_mean, dtype=np.float32)[None, :]
            self._latent_std = np.maximum(np.asarray(self.audio_cfg.latent_std, dtype=np.float32), 0.05)[None, :]

        self.entries: List[Dict[str, Any]] = []
        self.by_speaker: Dict[str, List[int]] = {}
        self.by_speaker_archetype: Dict[tuple, List[int]] = {}
        with self.manifest_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if int(item.get("num_frames", 0)) <= max_audio_frames:
                    idx = len(self.entries)
                    self.entries.append(item)
                    spk = str(item.get("speaker_id", "narrator"))
                    arch_i = int(item.get("archetype_id", 0))
                    self.by_speaker.setdefault(spk, []).append(idx)
                    self.by_speaker_archetype.setdefault((spk, arch_i), []).append(idx)

        # Optional per-persona embedding bank beside manifest (`persona_bank.json`)
        # enables per-token persona speaker_emb lookup when a single window spans multiple personas.
        self.persona_embs_by_arch: Dict[int, np.ndarray] = {}
        pbank_path = self.manifest_path.parent / "persona_bank.json"
        if pbank_path.is_file():
            try:
                pbank = json.loads(pbank_path.read_text(encoding="utf-8"))
                for entry_p in (pbank.values() if isinstance(pbank, dict) else []):
                    if isinstance(entry_p, dict) and "archetype_id" in entry_p and "embedding" in entry_p:
                        emb_p = np.asarray(entry_p["embedding"], dtype=np.float32)
                        if emb_p.shape == (self.cond_cfg.speaker_emb_dim,):
                            self.persona_embs_by_arch[int(entry_p["archetype_id"])] = emb_p
            except Exception:
                self.persona_embs_by_arch = {}

        self._ram_cache: Optional[List[Dict[str, Any]]] = None
        if self.preload_ram and self.entries:
            cache: List[Dict[str, Any]] = []
            for entry in self.entries:
                with np.load(self._resolve_shard(entry["shard"])) as data:
                    L = int(len(data["token_ids"]))
                    seg_k = (
                        data["segment_kinds"].astype(np.int16)
                        if "segment_kinds" in data
                        else np.zeros(L, dtype=np.int16)
                    )
                    arch_arr = (
                        data["archetype_ids"].astype(np.int16)
                        if "archetype_ids" in data
                        else np.full(L, int(data["archetype_id"]), dtype=np.int16)
                    )
                    lang_i = int(data["lang_id"]) if "lang_id" in data else 0
                    cache.append(
                        {
                            "mel": data["mel"].astype(np.float16),
                            "token_ids": data["token_ids"].astype(np.int32),
                            "durations": data["durations"].astype(np.int32),
                            "prosody": data["prosody"].astype(np.float16),
                            "emotions": data["emotions"].astype(np.float16),
                            "vocal_modes": data["vocal_modes"].astype(np.float16),
                            "idiolect": data["idiolect"].astype(np.float32),
                            "archetype_id": int(data["archetype_id"]),
                            "archetype_ids": arch_arr,
                            "speaker_emb": data["speaker_emb"].astype(np.float32),
                            "segment_kinds": seg_k,
                            "lang_id": lang_i,
                        }
                    )
            self._ram_cache = cache

    def __len__(self) -> int:
        return len(self.entries)

    def _resolve_shard(self, shard_ref: str) -> Path:
        normalized = shard_ref.replace("\\", "/")
        p = Path(normalized)
        return p if p.is_absolute() else (self.manifest_path.parent / p)

    def _load_item(self, idx: int) -> Dict[str, Any]:
        if self._ram_cache is not None:
            return self._ram_cache[idx]
        with np.load(self._resolve_shard(self.entries[idx]["shard"])) as data:
            L = int(len(data["token_ids"]))
            seg_k = (
                data["segment_kinds"].astype(np.int64)
                if "segment_kinds" in data
                else np.zeros(L, dtype=np.int64)
            )
            arch_arr = (
                data["archetype_ids"].astype(np.int64)
                if "archetype_ids" in data
                else np.full(L, int(data["archetype_id"]), dtype=np.int64)
            )
            lang_i = int(data["lang_id"]) if "lang_id" in data else 0
            return {
                "mel": data["mel"].astype(np.float32),
                "token_ids": data["token_ids"].astype(np.int64),
                "durations": data["durations"].astype(np.int64),
                "prosody": data["prosody"].astype(np.float32),
                "emotions": data["emotions"].astype(np.float32),
                "vocal_modes": data["vocal_modes"].astype(np.float32),
                "idiolect": data["idiolect"].astype(np.float32),
                "archetype_id": int(data["archetype_id"]),
                "archetype_ids": arch_arr,
                "speaker_emb": data["speaker_emb"].astype(np.float32),
                "segment_kinds": seg_k,
                "lang_id": lang_i,
            }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        entry = self.entries[idx]
        data = self._load_item(idx)

        mel = data["mel"].astype(np.float32)
        if self._latent_mean is not None and self._latent_std is not None:
            mel = (mel - self._latent_mean) / self._latent_std

        token_ids = data["token_ids"].astype(np.int64)
        durations = data["durations"].astype(np.int64)
        prosody = data["prosody"].astype(np.float32)
        emotions = _ensure_7axis_emotion(data["emotions"], len(token_ids))
        vocal_modes = data["vocal_modes"].astype(np.float32)
        idiolect = data["idiolect"].astype(np.float32)
        archetype_id = int(data["archetype_id"])
        archetype_ids = data["archetype_ids"].astype(np.int64)
        speaker_emb = data["speaker_emb"].astype(np.float32)
        segment_kinds = data["segment_kinds"].astype(np.int64)
        lang_id = int(data["lang_id"])

        # Cross-segment speaker sampling stays strictly within the SAME (speaker_id, archetype_id)
        # persona pool so deep gruff character segments never receive bright/narrator embeddings!
        spk_key = str(entry.get("speaker_id", "narrator"))
        same_persona_indices = self.by_speaker_archetype.get((spk_key, archetype_id), [])
        pool_indices = same_persona_indices if len(same_persona_indices) > 1 else self.by_speaker.get(spk_key, [])
        if self.is_train and len(pool_indices) > 1:
            other_idx = pool_indices[np.random.randint(0, len(pool_indices))]
            if other_idx != idx:
                speaker_emb = self._load_item(other_idx)["speaker_emb"].astype(np.float32)

        # Build per-token speaker_embs [L, D]: when a window contains multiple personas AND a
        # `persona_bank.json` exists, map each token's persona archetype to a same-persona embedding!
        L = len(token_ids)
        unique_archs = np.unique(archetype_ids)
        if len(unique_archs) > 1 and self.persona_embs_by_arch:
            speaker_embs_seq = np.broadcast_to(speaker_emb[None, :], (L, self.cond_cfg.speaker_emb_dim)).copy()
            for ua in unique_archs:
                ua_i = int(ua)
                pool_ua = self.by_speaker_archetype.get((spk_key, ua_i), [])
                if self.is_train and len(pool_ua) > 1:
                    pick = pool_ua[np.random.randint(0, len(pool_ua))]
                    emb_ua = self._load_item(pick)["speaker_emb"].astype(np.float32)
                elif ua_i in self.persona_embs_by_arch:
                    emb_ua = self.persona_embs_by_arch[ua_i]
                else:
                    continue
                speaker_embs_seq[archetype_ids == ua_i] = emb_ua
        else:
            speaker_embs_seq = np.broadcast_to(speaker_emb[None, :], (L, self.cond_cfg.speaker_emb_dim)).copy()

        # Exact latent-boundary-aligned short-window random crop augmentation (`~2-8 s`)
        if self.is_train and self.short_crop_prob > 0.0 and L > 42 and np.random.rand() < self.short_crop_prob:
            ends = np.cumsum(durations, dtype=np.int64)
            fold = self.subframe_fold
            if fold > 1:
                # Pick ONLY token boundaries falling cleanly on exact 40 ms latent frame borders!
                bounds = [0] + [i + 1 for i in range(L) if int(ends[i]) % fold == 0]
                candidates = [
                    (b0, b1)
                    for idx0, b0 in enumerate(bounds)
                    for b1 in bounds[idx0 + 1 :]
                    if 16 <= (b1 - b0) <= min(72, L - 1)
                ]
                if candidates:
                    s_idx, e_idx = candidates[int(np.random.randint(0, len(candidates)))]
                    f0_lat = (int(ends[s_idx - 1]) if s_idx > 0 else 0) // fold
                    f1_lat = int(ends[e_idx - 1]) // fold
                    if f1_lat > f0_lat and f1_lat <= mel.shape[0]:
                        mel = mel[f0_lat:f1_lat].copy()
                        token_ids = token_ids[s_idx:e_idx].copy()
                        durations = durations[s_idx:e_idx].copy()
                        prosody = prosody[s_idx:e_idx].copy()
                        emotions = emotions[s_idx:e_idx].copy()
                        vocal_modes = vocal_modes[s_idx:e_idx].copy()
                        segment_kinds = segment_kinds[s_idx:e_idx].copy()
                        archetype_ids = archetype_ids[s_idx:e_idx].copy()
                        speaker_embs_seq = speaker_embs_seq[s_idx:e_idx].copy()
                        L = len(token_ids)
            else:
                crop_L = int(np.random.randint(16, min(72, L - 1)))
                s_idx = int(np.random.randint(0, L - crop_L))
                e_idx = s_idx + crop_L
                f0 = int(ends[s_idx - 1]) if s_idx > 0 else 0
                f1 = int(ends[e_idx - 1])
                if f1 > f0 and f1 <= mel.shape[0]:
                    mel = mel[f0:f1].copy()
                    token_ids = token_ids[s_idx:e_idx].copy()
                    durations = durations[s_idx:e_idx].copy()
                    prosody = prosody[s_idx:e_idx].copy()
                    emotions = emotions[s_idx:e_idx].copy()
                    vocal_modes = vocal_modes[s_idx:e_idx].copy()
                    segment_kinds = segment_kinds[s_idx:e_idx].copy()
                    archetype_ids = archetype_ids[s_idx:e_idx].copy()
                    speaker_embs_seq = speaker_embs_seq[s_idx:e_idx].copy()
                    L = len(token_ids)

        # Emotion/vocal-mode dropout so the model stays natural when DAG omits optional tags.
        if self.is_train and np.random.rand() < self.cond_cfg.emotion_drop_prob:
            emotions = np.zeros_like(emotions)
            vocal_modes = np.zeros_like(vocal_modes)

        has_spk = 1.0 if float(np.linalg.norm(speaker_emb)) > 1e-3 else 0.0
        if self.is_train and has_spk > 0.0 and np.random.rand() < 0.20:
            has_spk = 0.0

        return {
            "mel": torch.from_numpy(mel),
            "token_ids": torch.from_numpy(token_ids),
            "durations": torch.from_numpy(durations),
            "prosody": torch.from_numpy(prosody),
            "emotions": torch.from_numpy(emotions),
            "vocal_modes": torch.from_numpy(vocal_modes),
            "idiolects": torch.from_numpy(np.broadcast_to(idiolect[None, :], (L, IDIOLECT_DIM)).copy()),
            "speaker_embs": torch.from_numpy(speaker_embs_seq),
            "has_speaker_emb": torch.full((L,), has_spk, dtype=torch.float32),
            "archetype_ids": torch.from_numpy(archetype_ids),
            "segment_kind_ids": torch.from_numpy(segment_kinds),
            "lang_ids": torch.full((L,), lang_id, dtype=torch.long),
        }


def collate_cfm_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length `[L]` phoneme and `[T]` latent/mel sequences cleanly into a batch."""
    B = len(batch)
    max_L = max(item["token_ids"].size(0) for item in batch)
    max_T = max(item["mel"].size(0) for item in batch)
    feat_dim = batch[0]["mel"].size(1)
    spk_dim = batch[0]["speaker_embs"].size(1)

    mel = torch.zeros(B, max_T, feat_dim, dtype=torch.float32)
    mel_mask = torch.zeros(B, max_T, dtype=torch.bool)
    token_ids = torch.zeros(B, max_L, dtype=torch.long)
    token_mask = torch.zeros(B, max_L, dtype=torch.bool)
    durations = torch.zeros(B, max_L, dtype=torch.long)
    prosody = torch.zeros(B, max_L, PROSODY_DIM, dtype=torch.float32)
    emotions = torch.zeros(B, max_L, len(EMOTION_AXES), dtype=torch.float32)
    vocal_modes = torch.zeros(B, max_L, len(VOCAL_MODE_AXES), dtype=torch.float32)
    idiolects = torch.zeros(B, max_L, IDIOLECT_DIM, dtype=torch.float32)
    speaker_embs = torch.zeros(B, max_L, spk_dim, dtype=torch.float32)
    has_speaker_emb = torch.zeros(B, max_L, dtype=torch.float32)
    archetype_ids = torch.zeros(B, max_L, dtype=torch.long)
    segment_kind_ids = torch.zeros(B, max_L, dtype=torch.long)
    lang_ids = torch.zeros(B, max_L, dtype=torch.long)

    for i, item in enumerate(batch):
        L = item["token_ids"].size(0)
        T = item["mel"].size(0)
        mel[i, :T] = item["mel"]
        mel_mask[i, :T] = True
        token_ids[i, :L] = item["token_ids"]
        token_mask[i, :L] = True
        durations[i, :L] = item["durations"]
        prosody[i, :L] = item["prosody"]
        emotions[i, :L] = item["emotions"]
        vocal_modes[i, :L] = item["vocal_modes"]
        idiolects[i, :L] = item["idiolects"]
        speaker_embs[i, :L] = item["speaker_embs"]
        if "has_speaker_emb" in item:
            has_speaker_emb[i, :L] = item["has_speaker_emb"]
        archetype_ids[i, :L] = item["archetype_ids"]
        if "segment_kind_ids" in item:
            segment_kind_ids[i, :L] = item["segment_kind_ids"]
        if "lang_ids" in item:
            lang_ids[i, :L] = item["lang_ids"]

    return {
        "mel": mel,
        "mel_mask": mel_mask,
        "token_ids": token_ids,
        "token_mask": token_mask,
        "durations": durations,
        "prosody": prosody,
        "emotions": emotions,
        "vocal_modes": vocal_modes,
        "idiolects": idiolects,
        "speaker_embs": speaker_embs,
        "has_speaker_emb": has_speaker_emb,
        "archetype_ids": archetype_ids,
        "segment_kind_ids": segment_kind_ids,
        "lang_ids": lang_ids,
    }
