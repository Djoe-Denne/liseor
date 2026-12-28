"""Auto-generate the clean latest-only listening UI (`index.html`) for Liseor-CFM v2.

Enforces the user's strict UI contract:
1. Keeps ONLY the latest generated audios (clears stale WAVs before copying).
2. Shows ONE clean player per card.
3. Displays VERBATIM what the engine sent to the checkpoint (Track A phonemes/timings +
   Track B speaker/archetype/segment_kind/idiolect/emotions/vocal_modes + ODE hyperparams)
   directly from `eval_wavs/compiled_prompts.json`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_dict(d: Dict[str, Any]) -> str:
    if not d:
        return "—"
    parts = []
    for k, v in d.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.2f}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _render_prompt_trace(entry: Dict[str, Any]) -> str:
    inf = entry.get("inference") or {}
    inf_line = (
        f"solver={inf.get('solver', '?')} | nfe={inf.get('nfe', '?')} | "
        f"guidance={inf.get('guidance_mode', 'cfg')} (cfg={inf.get('cfg_scale', '?')}) | "
        f"temp={inf.get('temperature', '?')} | sway={inf.get('sway_coef', '?')} | seed={inf.get('seed', '?')} | "
        f"codec={entry.get('target_type', '?')} ({entry.get('sample_rate', '?')} Hz)"
        + (" | purify_prefix=ON" if inf.get("purify_uncond_prefix") else "")
        + (" | streaming_vae=ON" if inf.get("streaming_vae") else "")
    )
    prompts: List[Dict[str, Any]] = []
    if "compiled_prompt" in entry and isinstance(entry["compiled_prompt"], dict):
        prompts = [entry["compiled_prompt"]]
    elif "compiled_prompts" in entry and isinstance(entry["compiled_prompts"], list):
        prompts = entry["compiled_prompts"]

    vmap = entry.get("voice_map") or {}
    kind_labels = {
        "dialogue": ("Dialogue", "kind-dlg"),
        "narration": ("Narration", "kind-nar"),
        "attribution": ("Incise", "kind-att"),
        "internal_monologue": ("Monologue interne", "kind-mono"),
    }

    blocks_html: List[str] = []
    for p_idx, p in enumerate(prompts):
        header = f"Fenêtre {p_idx + 1} (`{p.get('window_id', f'win_{p_idx}')}`) — {p.get('total_tokens', 0)} tokens (grille {p.get('subframe_ms', '?')} ms)"
        b_lines: List[str] = [f"<div class='trace-win'>{_esc(header)}</div>"]
        for bi, blk in enumerate(p.get("blocks") or []):
            spk = str(blk.get("speaker_id") or "")
            vkey = str(blk.get("voice_key") or vmap.get(spk) or "")
            seg_k = str(blk.get("segment_kind") or "narration")
            k_lbl, k_cls = kind_labels.get(seg_k, (seg_k, "kind-nar"))
            nids = blk.get("node_ids") or []
            nid_str = f" | nodes={nids}" if nids else ""
            voice_str = f" -> {vkey}" if vkey else ""
            meta_line = (
                f"Bloc #{bi + 1} | speaker={spk}{voice_str} | archetype={blk.get('archetype')} | "
                f"lang={blk.get('lang')} ({blk.get('num_tokens')} tok){nid_str}"
            )
            blk_text = str(blk.get("text") or "").strip()
            text_html = (
                f"<div class='trace-text'><span class='kind-pill {k_cls}'>{_esc(k_lbl)}</span> « {_esc(blk_text)} »</div>"
                if blk_text
                else f"<div class='trace-text muted'><span class='kind-pill {k_cls}'>{_esc(k_lbl)}</span> <em>(silence / transition)</em></div>"
            )
            idio_line = f"idiolect: {_fmt_dict(blk.get('idiolect') or {})}"
            emo_line = f"emotions: {_fmt_dict(blk.get('emotions') or {})}"
            mode_line = f"vocal_modes: {_fmt_dict(blk.get('vocal_modes') or {})}"
            track_a = str(blk.get("track_a") or "")
            b_lines.append(
                f"<div class='trace-block {k_cls}-border'>"
                f"<div class='trace-meta'>{_esc(meta_line)}</div>"
                f"{text_html}"
                f"<div class='trace-cond'>{_esc(idio_line)}<br>{_esc(emo_line)}<br>{_esc(mode_line)}</div>"
                f"<pre class='trace-phonemes'>{_esc(track_a)}</pre>"
                "</div>"
            )
        blocks_html.append("".join(b_lines))

    return (
        "<details class='prompt-details' open>"
        "<summary>Ce que le moteur envoie réellement au checkpoint (Track A + Track B + ODE)</summary>"
        f"<div class='trace-inf'>{_esc(inf_line)}</div>"
        + ("".join(blocks_html) if blocks_html else "<div class='trace-meta'>Aucun trace Track A/B (audio de validation brut)</div>")
        + "</details>"
    )


def build_listening_page(
    run_dir: Path,
    *,
    web_root: Path,
    wavs_store_dir: Path,
    wavs_url_prefix: str = "latest_wavs",
    run_label: Optional[str] = None,
) -> Path:
    """Copy ONLY the latest run's WAVs into `wavs_store_dir` and write a clean `index.html`."""
    run_dir = Path(run_dir)
    web_root = Path(web_root)
    wavs_store_dir = Path(wavs_store_dir)
    eval_dir = run_dir / "eval_wavs"
    diag_dir = run_dir / "diag_wavs"

    # 1. Clear ALL stale WAVs in wavs_store_dir so ONLY the latest run exists!
    wavs_store_dir.mkdir(parents=True, exist_ok=True)
    for old_wav in wavs_store_dir.glob("*.wav"):
        old_wav.unlink(missing_ok=True)

    # Ensure `web_root / wavs_url_prefix` points to `wavs_store_dir` (clean directory or NTFS junction)
    mount_path = web_root / wavs_url_prefix
    if mount_path.resolve() != wavs_store_dir.resolve():
        if not mount_path.exists():
            try:
                import subprocess

                subprocess.run(["cmd", "/c", "mklink", "/J", str(mount_path), str(wavs_store_dir)], check=True, capture_output=True)
            except Exception:
                mount_path.mkdir(parents=True, exist_ok=True)
                wavs_store_dir = mount_path

    # 2. Load metadata reports
    model_cfg: Dict[str, Any] = {}
    if (run_dir / "model_config.json").is_file():
        model_cfg = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    verify_rep: Dict[str, Any] = {}
    if (run_dir / "verify_report.json").is_file():
        verify_rep = json.loads((run_dir / "verify_report.json").read_text(encoding="utf-8"))
    wer_rep: Dict[str, Any] = {}
    if (run_dir / "wer_report.json").is_file():
        wer_rep = json.loads((run_dir / "wer_report.json").read_text(encoding="utf-8"))
    prompts_map: Dict[str, Dict[str, Any]] = {}
    if (eval_dir / "compiled_prompts.json").is_file():
        prompts_map = json.loads((eval_dir / "compiled_prompts.json").read_text(encoding="utf-8"))

    wer_by_file: Dict[str, Dict[str, Any]] = {
        str(f.get("file")): f for f in (wer_rep.get("files") or [])
    }

    # 3. Copy latest diag WAVs (D0/D1/D2) + eval WAVs (00..10)
    diag_cards: List[str] = []
    if diag_dir.is_dir():
        diag_titles = {
            "D0_gt_val_audiovae48k.wav": ("D0 — Plafond Codec Oracle (AudioVAE v2 48 kHz sur vrai humain unseen)", "Audio humain unseen encodé puis décodé par AudioVAE v2 48 kHz (sans CFM). Sert de plafond qualité."),
            "D0_gt_val_mel_to_vocos.wav": ("D0 — Plafond Vocodeur Oracle (Vocos 24 kHz sur vrai humain unseen)", "Mel GT humain décodé par Vocos."),
            "D1_val_model_gt_ipa_dur.wav": ("D1 — Liseor-CFM v2 sur passage validation (durées IPA réelles)", "Notre checkpoint V2 générant le même passage unseen avec durées humaines."),
            "D2_val_model_pred_dur.wav": ("D2 — Liseor-CFM v2 sur passage validation (durées prédites 100 % autonomes)", "Notre checkpoint V2 prédisant lui-même durées + prosodie sur le passage unseen."),
        }
        for wf in sorted(diag_dir.glob("*.wav")):
            dst = wavs_store_dir / wf.name
            shutil.copy2(wf, dst)
            title, desc = diag_titles.get(wf.name, (wf.name, "Sonde de validation"))
            spec = wer_rep.get("spectral_sharpness") or {}
            extra = (
                f"Val speaker: {spec.get('val_speaker_id', '?')} | z_std_ratio={spec.get('z_std_ratio', '?')} | "
                f"z_tgrad_ratio={spec.get('z_tgrad_ratio', '?')}"
            ) if spec else ""
            ts = int(dst.stat().st_mtime)
            diag_cards.append(
                "<div class='card'>"
                f"<h3>{_esc(title)}</h3>"
                f"<p class='desc'>{_esc(desc)}</p>"
                + (f"<div class='meta-pill'>{_esc(extra)}</div>" if extra else "")
                + f"<audio controls preload='metadata' src='{_esc(wavs_url_prefix)}/{_esc(wf.name)}?v={ts}'></audio>"
                "</div>"
            )

    eval_cards: List[str] = []
    if eval_dir.is_dir():
        for wf in sorted(eval_dir.glob("*.wav")):
            dst = wavs_store_dir / wf.name
            shutil.copy2(wf, dst)
            p_entry = prompts_map.get(wf.name) or {"file": wf.name, "title": wf.name}
            w_entry = wer_by_file.get(wf.name)
            wer_badge = ""
            hyp_html = ""
            if w_entry is not None:
                wp = float(w_entry.get("wer_pct", 0.0))
                cls = "ok" if wp <= 10.0 else ("warn" if wp <= 20.0 else "bad")
                wer_badge = f"<span class='badge {cls}'>Whisper WER: {wp:.1f}% ({w_entry.get('edits')}/{w_entry.get('ref_words')})</span>"
                hyp_html = f"<div class='whisper-hyp'><strong>Transcription Whisper aveugle :</strong> {_esc(w_entry.get('hypothesis', ''))}</div>"

            dur_s = p_entry.get("duration_s", "?")
            src_txt = p_entry.get("source_text", "")
            mode_val = p_entry.get("mode")
            vmap = p_entry.get("voice_map") or {}
            cast_pill = ""
            if mode_val or vmap:
                # Keep voice pill concise: only show voices actually used in compiled_prompts if present
                used_spks = set()
                for tr in (p_entry.get("compiled_prompts") or []):
                    for blk in (tr.get("blocks") or []):
                        if blk.get("speaker_id"):
                            used_spks.add(str(blk["speaker_id"]))
                v_items = [(k, v) for k, v in vmap.items() if (not used_spks or k in used_spks)]
                v_str = ", ".join(f"{k}={v}" for k, v in v_items) if v_items else ""
                pill_txt = (f"mode={mode_val}" if mode_val else "") + (f" | {v_str}" if v_str else "")
                if pill_txt:
                    cast_pill = f"<div class='meta-pill'>{_esc(pill_txt)}</div>"
            has_block_texts = any(
                bool(str(blk.get("text") or "").strip())
                for tr in (p_entry.get("compiled_prompts") or ([p_entry["compiled_prompt"]] if isinstance(p_entry.get("compiled_prompt"), dict) else []))
                for blk in (tr.get("blocks") or [])
            )
            n_wins = len(p_entry.get("compiled_prompts") or [])
            n_blks = sum(len(tr.get("blocks") or []) for tr in (p_entry.get("compiled_prompts") or []))
            if has_block_texts:
                src_html = f"<p class='source-txt'><span class='dur'>Durée : <strong>{dur_s} s</strong> · {n_wins} fenêtres · {n_blks} blocs (texte exact affiché ci-dessous par fenêtre et par bloc)</span></p>"
            elif src_txt:
                src_html = f"<p class='source-txt'><strong>Texte cible :</strong> « {_esc(src_txt)} » <span class='dur'>({dur_s} s)</span></p>"
            else:
                src_html = ""
            ts = int(dst.stat().st_mtime)
            eval_cards.append(
                "<div class='card'>"
                f"<div class='card-head'><h3>{_esc(p_entry.get('title', wf.name))}</h3>{wer_badge}</div>"
                + cast_pill
                + src_html
                + f"<audio controls preload='metadata' src='{_esc(wavs_url_prefix)}/{_esc(wf.name)}?v={ts}'></audio>"
                + hyp_html
                + _render_prompt_trace(p_entry)
                + "</div>"
            )

    audio_meta = model_cfg.get("audio") or {}
    codec_str = f"{audio_meta.get('target_type', 'audiovae_48k')} ({audio_meta.get('sample_rate', 48000)} Hz)"
    spec_s = wer_rep.get("spectral_sharpness") or {}
    title_str = run_label or f"Liseor-CFM v2 — {run_dir.name}"
    if wer_rep or verify_rep:
        kpi_items = [
            ("Run actif", title_str),
            ("Codec / Sortie", codec_str),
            ("Primary WER", f"{wer_rep.get('primary_wer_pct', '?')}%"),
            ("Secondary WER", f"{wer_rep.get('secondary_wer_pct', '?')}%"),
            ("Contraste latent (z_std)", f"{spec_s.get('z_std_ratio', '?')}x"),
            ("Horloge 600 ms", f"{verify_rep.get('clock_actual_ms', '?')} ms (drop {verify_rep.get('clock_silence_drop_db', '?')} dB)"),
            ("Étirement vaste", f"{verify_rep.get('stretch_ratio', '?')}x"),
            ("Whisper vs Shout", f"{verify_rep.get('whisper_vs_shout_rms_db', '?')} dB"),
        ]
    else:
        tot_dur = sum(float(v.get("duration_s") or 0.0) for v in prompts_map.values() if isinstance(v, dict))
        modes = sorted({str(v.get("mode")) for v in prompts_map.values() if isinstance(v, dict) and v.get("mode")})
        kpi_items = [
            ("Run actif", title_str),
            ("Codec / Sortie", codec_str),
            ("Scènes générées", str(len(eval_cards))),
            ("Durée audio totale", f"{int(tot_dur // 60)} min {tot_dur % 60:.1f} s ({tot_dur:.1f} s)"),
            ("Modes testés", " / ".join(modes) if modes else "—"),
        ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='kpi-k'>{_esc(k)}</div><div class='kpi-v'>{_esc(v)}</div></div>"
        for k, v in kpi_items
    )

    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate" />
<title>{_esc(title_str)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); max-width:1160px; margin-inline:auto; line-height:1.45; }}
  h1 {{ margin:0 0 6px; font-size:1.55rem; }}
  .sub {{ color:var(--muted); margin:0 0 18px; font-size:0.92rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .kpi-k {{ color:var(--muted); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-v {{ font-weight:600; font-size:1.0rem; margin-top:2px; }}
  h2 {{ margin:26px 0 12px; font-size:1.15rem; border-bottom:1px solid var(--border); padding-bottom:6px; color:var(--accent); }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:14px; }}
  .card-head {{ display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }}
  .card h3 {{ margin:0 0 6px; font-size:1.04rem; }}
  .desc, .source-txt {{ margin:4px 0 10px; color:#c9d1d9; font-size:0.93rem; }}
  .dur {{ color:var(--muted); font-size:0.85rem; }}
  audio {{ width:100%; margin:6px 0 10px; }}
  .badge {{ font-size:0.78rem; padding:3px 9px; border-radius:999px; font-weight:600; }}
  .badge.ok {{ background:rgba(63,185,80,0.18); color:var(--ok); border:1px solid rgba(63,185,80,0.4); }}
  .badge.warn {{ background:rgba(210,153,34,0.18); color:var(--warn); border:1px solid rgba(210,153,34,0.4); }}
  .badge.bad {{ background:rgba(248,81,73,0.18); color:var(--bad); border:1px solid rgba(248,81,73,0.4); }}
  .whisper-hyp {{ font-size:0.86rem; color:var(--muted); background:#0b0f14; border:1px solid #21262d; border-radius:8px; padding:7px 10px; margin-bottom:10px; }}
  .meta-pill {{ display:inline-block; font-size:0.8rem; color:var(--accent); background:rgba(88,166,255,0.1); border:1px solid rgba(88,166,255,0.28); padding:3px 9px; border-radius:8px; margin-bottom:8px; }}
  .prompt-details {{ background:#0b0f14; border:1px solid #262c36; border-radius:9px; padding:10px 12px; margin-top:6px; }}
  .prompt-details summary {{ cursor:pointer; font-weight:600; font-size:0.86rem; color:#79c0ff; }}
  .trace-inf {{ font-family:ui-monospace,Consolas,monospace; font-size:0.78rem; color:#a5d6ff; margin:8px 0; padding:5px 8px; background:#121821; border-radius:6px; }}
  .trace-win {{ font-size:0.86rem; font-weight:700; color:#79c0ff; margin:12px 0 6px; padding-bottom:3px; border-bottom:1px dashed #262c36; }}
  .trace-block {{ border-left:3px solid #30363d; padding:6px 0 6px 10px; margin:8px 0; background:#0f141c; border-radius:0 6px 6px 0; }}
  .trace-block.kind-dlg-border {{ border-left-color:#3fb950; }}
  .trace-block.kind-nar-border {{ border-left-color:#58a6ff; }}
  .trace-block.kind-att-border {{ border-left-color:#d29922; }}
  .trace-block.kind-mono-border {{ border-left-color:#bc8cff; }}
  .trace-meta {{ font-family:ui-monospace,Consolas,monospace; font-size:0.78rem; color:#8b949e; font-weight:600; }}
  .trace-text {{ font-size:0.95rem; color:#f0f6fc; margin:5px 0 6px; line-height:1.45; }}
  .trace-text.muted {{ color:var(--muted); font-size:0.85rem; }}
  .kind-pill {{ display:inline-block; font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.03em; padding:2px 7px; border-radius:999px; margin-right:6px; vertical-align:middle; }}
  .kind-pill.kind-dlg {{ background:rgba(63,185,80,0.2); color:#56d364; border:1px solid rgba(63,185,80,0.45); }}
  .kind-pill.kind-nar {{ background:rgba(88,166,255,0.2); color:#79c0ff; border:1px solid rgba(88,166,255,0.45); }}
  .kind-pill.kind-att {{ background:rgba(210,153,34,0.2); color:#e3b341; border:1px solid rgba(210,153,34,0.45); }}
  .kind-pill.kind-mono {{ background:rgba(188,140,255,0.2); color:#d2a8ff; border:1px solid rgba(188,140,255,0.45); }}
  .trace-cond {{ font-family:ui-monospace,Consolas,monospace; font-size:0.75rem; color:#9ecbff; margin:3px 0; }}
  .trace-phonemes {{ font-family:ui-monospace,Consolas,monospace; font-size:0.76rem; color:#d2a8ff; background:#11161d; padding:6px 9px; border-radius:6px; white-space:pre-wrap; word-break:break-word; margin:4px 0 0; }}
</style>
</head>
<body>
  <h1>{_esc(title_str)}</h1>
  <p class="sub">Uniquement les derniers audios générés (1 lecteur par carte) + trace exacte Track A / Track B / ODE envoyée au checkpoint.</p>
  <div class="kpis">{kpi_html}</div>
  {(f"<h2>Sondes de validation (D0 Plafond Codec vs D1 / D2 Modèle)</h2>{''.join(diag_cards)}" if diag_cards else "")}
  <h2>Scènes dramatiques &amp; tests (avec prompts compilés exacts)</h2>
  {"".join(eval_cards) if eval_cards else "<p class='sub'>Aucun audio eval_wavs généré pour ce run.</p>"}
</body>
</html>
"""
    index_path = web_root / "index.html"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(page, encoding="utf-8")
    print(f"[UI] Wrote latest-only listening page -> {index_path} ({len(diag_cards)} diag + {len(eval_cards)} eval cards)", flush=True)
    return index_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean latest-only Liseor-CFM v2 listening UI.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--web-root", type=Path, required=True)
    ap.add_argument("--wavs-store-dir", type=Path, required=True)
    ap.add_argument("--wavs-url-prefix", default="latest_wavs")
    ap.add_argument("--run-label", default=None)
    args = ap.parse_args()
    build_listening_page(
        args.run_dir,
        web_root=args.web_root,
        wavs_store_dir=args.wavs_store_dir,
        wavs_url_prefix=args.wavs_url_prefix,
        run_label=args.run_label,
    )


if __name__ == "__main__":
    main()
