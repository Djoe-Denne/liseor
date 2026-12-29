"""Automated blind French Whisper WER judge + inference sweep for Liseor-CFM v2.

Hardened after 3-agent audit (closing T-5 + AudioVAE v2 48 kHz support):
- Fails hard when required primary WAVs are missing (`missing_primary` -> `wer_pass = False`).
- Evaluates BOTH primary narration (`< 10%` WER) AND secondary acting/female showcases (`< 20%` WER).
- Sweeps V2 AudioVAE inference settings (`temperature=1.0`, `cfg_scale=1.5/2.0/2.5`, `nfe=24/32`)
  or legacy Mel settings automatically from `model_config.json`.
- Renders D0 (GT codec round-trip), D1 (GT durations), D2 (predicted durations) + latent/mel
  contrast sharpness metrics (`z_std_ratio`, `z_tgrad_ratio`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from .config import ModelConfig
from .dataset import LiseorCFMDataset
from .model import LiseorCFM, decode_target_to_wav
from .verify_suite import run_verification_suite

# Exact references for the copyright-free synthetic WAVs produced by `verify_suite.py`
SYNTHETIC_REFERENCES: Dict[str, str] = {
    "00_unseen_narration_14s.wav": (
        "La pluie glacée fouettait les pavés de la cour depuis le début de la nuit. "
        "Personne ne bougeait près des remparts, mais les gardes observaient le gouffre vaste devant la porte. "
        "Le vent soufflait fort sur les pierres humides et froides."
    ),
    "01_clock_600ms.wav": "La pluie tomba. Personne ne bougea.",
    "02_stretch_vaste_base.wav": "C'est un monde vaste.",
    "02_stretch_vaste_1p8x.wav": "C'est un monde vaste.",
    "02_stretch_vaste_2p4x.wav": "C'est un monde vaste.",
    "03_narrator_contamination.wav": "Ne bouge pas ! souffla le jeune guetteur. Le vent glacé balayait la cour.",
    "04_acting_fear_shout_tremor.wav": "Reculez vite devant la brèche !",
    "06_cour_de_garde_scene.wav": (
        "La pluie glacée fouettait les pavés de la cour. "
        "Ne bouge pas, recrue ! gronda le vétéran dans l'ombre. "
        "C'est un gouffre vaste, capitaine, quelque chose approche !"
    ),
    "07_female_voice_showcase.wav": (
        "La pluie glacée fouettait les pavés de la cour. Personne ne bougeait près des remparts. "
        "Vous croyez vraiment que cette porte tiendra jusqu'à l'aube ?"
    ),
    "08_lebert_literary_showcase.wav": (
        "Au cœur de la nuit, trois hommes veillaient d'un œil sombre devant la grille... "
        "Leur sœur avait promis de revenir avant l'aube, mais le silence demeurait absolu."
    ),
    "09_female_young_acting_showcase.wav": (
        "Ouvrez cette porte tout de suite ! Vous m'entendez ? "
        "cria-t-elle en frappant le bois lourd. Personne ne répondit derrière le mur."
    ),
    "10_whisper_emphase_warm_showcase.wav": (
        "Chut, ne fais aucun bruit, quelqu'un écoute derrière la cloison. "
        "Ne crains rien, mon ami, nous sommes enfin en sécurité."
    ),
}

PRIMARY_FILES = (
    "00_unseen_narration_14s.wav",
    "01_clock_600ms.wav",
    "02_stretch_vaste_base.wav",
    "06_cour_de_garde_scene.wav",
)

SECONDARY_ACTING_FILES = (
    "04_acting_fear_shout_tremor.wav",
    "07_female_voice_showcase.wav",
    "08_lebert_literary_showcase.wav",
    "09_female_young_acting_showcase.wav",
    "10_whisper_emphase_warm_showcase.wav",
)


def normalize_fr_words(text: str) -> List[str]:
    """Normalize French text for fair WER comparison (lowercase, strip punct, split elisions)."""
    t = text.lower().replace("’", "'").replace("œ", "oe").replace("æ", "ae")
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    t = t.replace("'", " ")
    return [w for w in t.split() if w]


def word_error_rate(ref: str, hyp: str) -> Tuple[float, int, int]:
    """Return `(wer_ratio, edit_distance, ref_word_count)` using exact Levenshtein DP."""
    r = normalize_fr_words(ref)
    h = normalize_fr_words(hyp)
    if not r:
        return (0.0 if not h else 1.0), len(h), 0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    edits = dp[-1]
    return float(edits) / float(len(r)), int(edits), len(r)


# French archiphoneme folding so subtle dialectal / espeak vs Whisper spelling pairs
# (`e/ɛ`, `o/ɔ`, `ø/œ`, `a/ɑ`, `ɛ̃/œ̃`) are treated as homophonous during QC triage.
_ARCHIPHONEME_MAP = {
    "ɛ": "e",
    "ɔ": "o",
    "œ": "ø",
    "ɑ": "a",
    "œ̃": "ɛ̃",
    "ə": "ø",
}

_FR_DIGITS = {
    "0": "zéro", "1": "un", "2": "deux", "3": "trois", "4": "quatre",
    "5": "cinq", "6": "six", "7": "sept", "8": "huit", "9": "neuf",
    "10": "dix", "11": "onze", "12": "douze", "13": "treize", "14": "quatorze",
    "15": "quinze", "16": "seize", "20": "vingt", "30": "trente",
    "40": "quarante", "50": "cinquante", "60": "soixante", "100": "cent",
    "1000": "mille",
}


def _tokenize_fr_with_surface(text: str) -> Tuple[List[str], List[str]]:
    """Return `(norm_keys, accented_surface_words)` aligned 1-to-1 for French G2P QC.

    Preserves French accents (`é/è/ê/à/ç`) and elisions (`s'`, `l'`, `j'`) in `surface` so
    `FrenchG2P` / `espeak-ng` pronounces French words natively instead of spelling letters or
    falling back to English on stripped stems (`volees`, `plantee`, `s`).
    """
    t = text.replace("’", "'").replace("œ", "oe").replace("æ", "ae")
    raw_tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", t)
    norms: List[str] = []
    surfaces: List[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        # Keep French elision attached to the following word in surface (`s'en` -> 1 token)
        # OR if split on apostrophe for alignment, track joined surface cleanly.
        nfd = "".join(c for c in unicodedata.normalize("NFD", low) if unicodedata.category(c) != "Mn")
        key = re.sub(r"[^a-z0-9]", "", nfd)
        if not key:
            continue
        norms.append(key)
        surfaces.append(low)
    return norms, surfaces


def _fold_fr_phonemes(surface_words: Sequence[str], g2p: Any) -> List[str]:
    """Phonemize accented French surface words and fold near-homophonous French vowel pairs."""
    expanded = " ".join(_FR_DIGITS.get(w, w) for w in surface_words if w)
    if not expanded:
        return []
    out: List[str] = []
    for wp in g2p.phonemize_words(expanded):
        for ph in wp.phonemes:
            if not ph or ph.startswith("<"):
                continue
            out.append(_ARCHIPHONEME_MAP.get(ph, ph))
    return out


def _seq_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, xa in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, xb in enumerate(b, start=1):
            cur = dp[j]
            cost = 0 if xa == xb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return int(dp[-1])


def compute_phonemic_qc_diff(
    ref_text: str,
    hyp_text: str,
    g2p: Optional[Any] = None,
    *,
    per_threshold: float = 0.22,
) -> Dict[str, Any]:
    """Align Whisper `hyp_text` against `ref_text` and filter out French homophones via G2P.

    Preserves French accents and apostrophes during G2P conversion so homophones
    (`"deux"`/`"2"`, `"s'en mettre"`/`"cent mètres"`, `"regardées"`/`"regardés"`,
    `"l'Épine et"`/`"l'épiner"`) are cleanly filtered while genuine mispronunciations
    are isolated with exact IPA diffs and ref-word offsets for Studio UI triage.
    """
    import difflib
    from .phonemes import FrenchG2P

    g2p_inst = g2p if g2p is not None else FrenchG2P(backend="auto")
    ref_keys, ref_surf = _tokenize_fr_with_surface(ref_text)
    hyp_keys, hyp_surf = _tokenize_fr_with_surface(hyp_text)

    sm = difflib.SequenceMatcher(None, ref_keys, hyp_keys, autojunk=False)
    raw_word_edits = 0
    homophones_filtered = 0
    issues: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        span_edits = max(i2 - i1, j2 - j1)
        raw_word_edits += span_edits
        ref_span_surf = ref_surf[i1:i2]
        hyp_span_surf = hyp_surf[j1:j2]
        ref_phrase = " ".join(ref_span_surf).strip()
        hyp_phrase = " ".join(hyp_span_surf).strip()

        ref_phs = _fold_fr_phonemes(ref_span_surf, g2p_inst)
        hyp_phs = _fold_fr_phonemes(hyp_span_surf, g2p_inst)
        ph_edits = _seq_edit_distance(ref_phs, hyp_phs)
        denom = max(len(ref_phs), len(hyp_phs), 1)
        per = float(ph_edits) / float(denom)

        # Exact homophones (0 edits) or subtle single-schwa/liaison diffs (PER <= threshold) are filtered out
        is_homophone = (ph_edits == 0) or (per <= per_threshold and not (len(ref_phs) == 0 or len(hyp_phs) == 0))
        if is_homophone:
            homophones_filtered += span_edits
        else:
            issues.append(
                {
                    "tag": tag,
                    "ref_phrase": ref_phrase,
                    "hyp_phrase": hyp_phrase,
                    "ref_word_start": int(i1),
                    "ref_word_end": int(i2),
                    "ref_ipa": " ".join(ref_phs),
                    "hyp_ipa": " ".join(hyp_phs),
                    "phoneme_edits": int(ph_edits),
                    "per_pct": round(per * 100.0, 1),
                }
            )

    wer, edits, n_ref = word_error_rate(ref_text, hyp_text)
    status = "mismatch" if issues else ("homophone_only" if raw_word_edits > 0 else "clean")
    return {
        "status": status,
        "raw_wer_pct": round(wer * 100.0, 2),
        "raw_edits": int(edits),
        "ref_words": int(n_ref),
        "homophones_filtered": int(homophones_filtered),
        "phonemic_issue_count": len(issues),
        "issues": issues,
    }


def evaluate_wavs_wer(
    wav_dir: Path,
    *,
    whisper_model: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "float16",
    references: Optional[Dict[str, str]] = None,
    pass_threshold_pct: float = 10.0,
    secondary_threshold_pct: float = 20.0,
    loaded_model: Optional[object] = None,
) -> Dict[str, Any]:
    """Transcribe all synthetic WAVs blind in French via `faster-whisper` and compute exact WER."""
    import librosa

    refs = references or SYNTHETIC_REFERENCES
    if loaded_model is not None:
        w_model = loaded_model
    else:
        from faster_whisper import WhisperModel

        w_model = WhisperModel(whisper_model, device=device, compute_type=compute_type)

    results: List[Dict[str, Any]] = []
    missing_primary: List[str] = []
    tot_edits = 0
    tot_words = 0
    primary_edits = 0
    primary_words = 0
    sec_edits = 0
    sec_words = 0

    for fname, ref in refs.items():
        p = wav_dir / fname
        if not p.is_file():
            if fname in PRIMARY_FILES:
                missing_primary.append(fname)
            continue
        wav_16k, _ = librosa.load(str(p), sr=16_000, mono=True)
        segs, _ = w_model.transcribe(wav_16k.astype(np.float32), language="fr", beam_size=5, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        wer, edits, n_words = word_error_rate(ref, hyp)
        tot_edits += edits
        tot_words += n_words
        if fname in PRIMARY_FILES:
            primary_edits += edits
            primary_words += n_words
        elif fname in SECONDARY_ACTING_FILES:
            sec_edits += edits
            sec_words += n_words
        results.append(
            {
                "file": fname,
                "wer_pct": round(wer * 100.0, 2),
                "edits": edits,
                "ref_words": n_words,
                "reference": ref,
                "hypothesis": hyp,
            }
        )

    # T-5 fix: missing primary files or 0 evaluated words MUST FAIL HARD (never 0.0% pass!)
    overall_wer_pct = round(100.0 * tot_edits / tot_words, 2) if tot_words > 0 else 100.0
    primary_wer_pct = round(100.0 * primary_edits / primary_words, 2) if primary_words > 0 else 100.0
    secondary_wer_pct = round(100.0 * sec_edits / sec_words, 2) if sec_words > 0 else None
    sec_ok = True if secondary_wer_pct is None else (secondary_wer_pct < secondary_threshold_pct)
    wer_pass = (len(missing_primary) == 0) and (primary_words > 0) and (primary_wer_pct < pass_threshold_pct) and sec_ok
    return {
        "whisper_model": whisper_model,
        "overall_wer_pct": overall_wer_pct,
        "primary_wer_pct": primary_wer_pct,
        "secondary_wer_pct": secondary_wer_pct,
        "missing_primary": missing_primary,
        "pass_threshold_pct": pass_threshold_pct,
        "secondary_threshold_pct": secondary_threshold_pct,
        "wer_pass": bool(wer_pass),
        "files": results,
    }


@torch.inference_mode()
def render_val_ab_probes(
    model: LiseorCFM,
    val_manifest: Path,
    out_dir: Path,
    *,
    vocos_model: Optional[object] = None,
    audiovae_model: Optional[object] = None,
    nfe: int = 24,
    cfg_scale: float = 2.0,
    temperature: float = 1.0,
    sway_coef: float = -0.5,
    solver: str = "rk2",
) -> Dict[str, float]:
    """Render D0 (GT codec round-trip), D1 (GT durs), and D2 (predicted durs) on first French val item."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = LiseorCFMDataset(
        val_manifest, cond_cfg=model.cfg.cond, audio_cfg=model.cfg.audio, is_train=False, preload_ram=False
    )
    if len(ds) == 0:
        return {}
    # Pick first French validation item so D0/D1/D2 are always French studio narration!
    pick_i = 0
    for i, ent in enumerate(ds.entries):
        if str(ent.get("lang", "fr")).lower().startswith("fr") and not str(ent.get("speaker_id", "")).startswith("ears_"):
            pick_i = i
            break
    item = ds[pick_i]
    w0, sr = decode_target_to_wav(item["mel"], model.cfg, vocos_model=vocos_model, audiovae_model=audiovae_model)
    d0_name = "D0_gt_val_audiovae48k.wav" if model.cfg.audio.is_audiovae else "D0_gt_val_mel_to_vocos.wav"
    sf.write(out_dir / d0_name, w0, sr)

    has_spk = item.get("has_speaker_emb")
    if has_spk is None:
        has_spk = torch.zeros_like(item["token_ids"], dtype=torch.float32)
    inp_base = {
        "token_ids": item["token_ids"],
        "archetype_ids": item["archetype_ids"],
        "segment_kind_ids": item.get("segment_kind_ids", torch.zeros_like(item["token_ids"])),
        "lang_ids": item.get("lang_ids", torch.zeros_like(item["token_ids"])),
        "speaker_embs": item["speaker_embs"],
        "has_speaker_emb": has_spk,
        "idiolects": item["idiolects"],
        "emotions": item["emotions"],
        "vocal_modes": item["vocal_modes"],
    }
    out_gt = model.synthesize(
        dict(inp_base, dur_overrides=item["durations"]),
        nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=42,
    )
    out_pr = model.synthesize(
        inp_base,
        nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=42,
    )
    w1, _ = decode_target_to_wav(out_gt["mel"], model.cfg, vocos_model=vocos_model, audiovae_model=audiovae_model)
    w2, _ = decode_target_to_wav(out_pr["mel"], model.cfg, vocos_model=vocos_model, audiovae_model=audiovae_model)
    sf.write(out_dir / "D1_val_model_gt_ipa_dur.wav", w1, sr)
    sf.write(out_dir / "D2_val_model_pred_dur.wav", w2, sr)

    gt_np = item["mel"].numpy()
    pr_np = out_gt["mel"][0].detach().float().cpu().numpy()
    d0_std = float(gt_np.std())
    d1_std = float(pr_np.std())
    d0_tg = float(np.mean(np.abs(np.diff(gt_np, axis=0))))
    d1_tg = float(np.mean(np.abs(np.diff(pr_np, axis=0))))
    return {
        "val_index": pick_i,
        "val_speaker_id": str(ds.entries[pick_i].get("speaker_id", "")),
        "d0_std": round(d0_std, 4),
        "d1_std": round(d1_std, 4),
        "z_std_ratio": round(d1_std / max(d0_std, 1e-6), 4),
        "d0_time_grad": round(d0_tg, 4),
        "d1_time_grad": round(d1_tg, 4),
        "z_tgrad_ratio": round(d1_tg / max(d0_tg, 1e-6), 4),
    }


def sweep_and_evaluate(
    run_dir: Path,
    val_manifest: Optional[Path] = None,
    device: str = "cuda",
    whisper_model: str = "large-v3-turbo",
    vocos_ckpt: Optional[Path] = None,
    audiovae_dir: Optional[Path] = None,
    eval_subdir: str = "eval_wavs",
    diag_subdir: str = "diag_wavs",
    report_name: str = "wer_report.json",
) -> Dict[str, Any]:
    """Sweep inference hyperparameters on the best EMA checkpoint and pick lowest WER."""
    cfg = ModelConfig.load_json(run_dir / "model_config.json")
    ckpt_path = run_dir / "ckpt_best.pt" if (run_dir / "ckpt_best.pt").is_file() else (run_dir / "ckpt_final.pt")
    dev = torch.device(device)
    model = LiseorCFM(cfg).to(dev)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["ema_model"])
    model.eval()
    is_vae = cfg.audio.is_audiovae
    print(f"[WER_JUDGE] Loaded {ckpt_path.name} (step={ck.get('step')}, target={cfg.audio.target_type}) on {dev}", flush=True)

    audiovae = None
    vocos = None
    if is_vae:
        from .audiovae_wrapper import VoxCPM2AudioVAE

        audiovae = VoxCPM2AudioVAE(model_dir=audiovae_dir, device=device)
        candidates = [
            {"solver": "rk2", "temperature": 1.00, "cfg_scale": 2.00, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 0.96, "cfg_scale": 2.00, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 0.92, "cfg_scale": 2.00, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 1.00, "cfg_scale": 1.50, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 1.00, "cfg_scale": 2.50, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 0.95, "cfg_scale": 2.00, "sway_coef": -0.5, "nfe": 32},
        ]
    else:
        from vocos import Vocos

        if vocos_ckpt is not None and vocos_ckpt.is_file():
            from .vocos_finetune import load_finetuned_vocos

            vocos = load_finetuned_vocos(vocos_ckpt, device=dev)
        else:
            vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
        candidates = [
            {"solver": "rk2", "temperature": 0.80, "cfg_scale": 1.15, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 0.85, "cfg_scale": 1.00, "sway_coef": -0.5, "nfe": 24},
            {"solver": "rk2", "temperature": 0.75, "cfg_scale": 1.30, "sway_coef": 0.0, "nfe": 24},
            {"solver": "euler", "temperature": 0.80, "cfg_scale": 1.25, "sway_coef": -0.5, "nfe": 36},
        ]

    best_cfg = candidates[0]
    best_score = (999.0, 999.0)
    sweep_log: List[Dict[str, Any]] = []
    compute_type = "float16" if device == "cuda" else "int8"
    from faster_whisper import WhisperModel

    shared_whisper = WhisperModel(whisper_model, device=device, compute_type=compute_type)

    speaker_bank: Optional[Dict[str, Any]] = None
    for bank_cand in (
        (val_manifest.parent / "speaker_bank.json") if val_manifest is not None else None,
        run_dir / "speaker_bank.json",
    ):
        if bank_cand is not None and bank_cand.is_file():
            speaker_bank = json.loads(bank_cand.read_text(encoding="utf-8"))
            print(f"[WER_JUDGE] Loaded speaker bank ({len(speaker_bank)} voices) from {bank_cand.name}", flush=True)
            break

    for idx, cand in enumerate(candidates):
        tmp_dir = run_dir / f"_sweep_{idx}"
        run_verification_suite(
            model,
            g2p_backend="auto",
            wav_out_dir=tmp_dir,
            use_vocos=not is_vae,
            vocos_ckpt=vocos_ckpt,
            audiovae_model=audiovae,
            speaker_bank=speaker_bank,
            nfe=cand["nfe"],
            cfg_scale=cand["cfg_scale"],
            temperature=cand["temperature"],
            sway_coef=cand["sway_coef"],
            solver=cand["solver"],
        )
        wrep = evaluate_wavs_wer(
            tmp_dir,
            whisper_model=whisper_model,
            device=device,
            compute_type=compute_type,
            loaded_model=shared_whisper,
        )
        entry = {
            **cand,
            "primary_wer_pct": wrep["primary_wer_pct"],
            "secondary_wer_pct": wrep["secondary_wer_pct"],
            "overall_wer_pct": wrep["overall_wer_pct"],
        }
        sweep_log.append(entry)
        print(f"[WER_SWEEP] {entry}", flush=True)
        score = (float(wrep["primary_wer_pct"]), float(wrep["overall_wer_pct"]))
        if score < best_score:
            best_score = score
            best_cfg = cand

    eval_dir = run_dir / eval_subdir
    vrep = run_verification_suite(
        model,
        g2p_backend="auto",
        out_json=run_dir / "verify_report.json",
        wav_out_dir=eval_dir,
        use_vocos=not is_vae,
        vocos_ckpt=vocos_ckpt,
        audiovae_model=audiovae,
        speaker_bank=speaker_bank,
        nfe=best_cfg["nfe"],
        cfg_scale=best_cfg["cfg_scale"],
        temperature=best_cfg["temperature"],
        sway_coef=best_cfg["sway_coef"],
        solver=best_cfg["solver"],
        check_acoustics=True,
    )
    final_wer = evaluate_wavs_wer(
        eval_dir,
        whisper_model=whisper_model,
        device=device,
        compute_type=compute_type,
        loaded_model=shared_whisper,
    )
    final_wer["best_inference_cfg"] = best_cfg
    final_wer["sweep"] = sweep_log
    final_wer["verify_all_passed"] = vrep.all_passed

    for idx in range(len(candidates)):
        shutil.rmtree(run_dir / f"_sweep_{idx}", ignore_errors=True)

    if val_manifest is not None and val_manifest.is_file():
        spec_metrics = render_val_ab_probes(
            model,
            val_manifest,
            run_dir / diag_subdir,
            vocos_model=vocos,
            audiovae_model=audiovae,
            nfe=best_cfg["nfe"],
            cfg_scale=best_cfg["cfg_scale"],
            temperature=best_cfg["temperature"],
            sway_coef=best_cfg["sway_coef"],
            solver=best_cfg["solver"],
        )
        final_wer["spectral_sharpness"] = spec_metrics

    (run_dir / report_name).write_text(json.dumps(final_wer, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[WER_FINAL] primary_wer={final_wer['primary_wer_pct']}% | secondary_wer={final_wer.get('secondary_wer_pct')}% | "
        f"overall_wer={final_wer['overall_wer_pct']}% | wer_pass={final_wer['wer_pass']} | "
        f"verify_all_passed={vrep.all_passed} | sharpness={final_wer.get('spectral_sharpness')} | cfg={best_cfg}",
        flush=True,
    )
    return final_wer


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind French Whisper WER judge + inference sweep.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, default=None)
    ap.add_argument("--vocos-ckpt", type=Path, default=None)
    ap.add_argument("--audiovae-dir", type=Path, default=None)
    ap.add_argument("--eval-subdir", default="eval_wavs")
    ap.add_argument("--diag-subdir", default="diag_wavs")
    ap.add_argument("--report-name", default="wer_report.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if wer_pass or verify_all_passed is False.")
    args = ap.parse_args()
    rep = sweep_and_evaluate(
        args.run_dir,
        val_manifest=args.val_manifest,
        device=args.device,
        whisper_model=args.whisper_model,
        vocos_ckpt=args.vocos_ckpt,
        audiovae_dir=args.audiovae_dir,
        eval_subdir=args.eval_subdir,
        diag_subdir=args.diag_subdir,
        report_name=args.report_name,
    )
    if args.strict and (not rep.get("wer_pass") or not rep.get("verify_all_passed")):
        sys.exit(2)


if __name__ == "__main__":
    main()
