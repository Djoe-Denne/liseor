"""Local CPU pre-trim & transparent Opus 80k mono 48 kHz packer for fast RunPod upload.

Shrinks a multi-voice audiobook manifest (e.g. 147 h / 7.5 GB of full 44.1 kHz stereo M4Bs)
down to ONLY the exact selected chapters (~75 h / ~2.3 GB) in transparent 48 kHz Opus 80 kbps
mono `.mka` containers with exact chapter metadata + matching trimmed EPUBs (1-to-1 chapter
correspondence!). Uses <= 40% CPU workers and 0% GPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .align_book import (
    AudioChapter,
    EpubChapter,
    match_audio_and_epub_chapters,
    read_epub_chapters,
    read_m4b_chapters,
)
from .conditioning_extractors import select_expressive_chapters
from .features import audit_audio_studio_quality


def _write_trimmed_epub(chapters: List[EpubChapter], out_epub: Path, title: str) -> None:
    """Write a clean DRM-free EPUB containing ONLY the exact selected chapters in order."""
    with zipfile.ZipFile(out_epub, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        man_items = []
        spine_items = []
        for i, ec in enumerate(chapters):
            cid = f"ch{i:03d}"
            href = f"{cid}.xhtml"
            man_items.append(f'<item id="{cid}" href="{href}" media-type="application/xhtml+xml"/>')
            spine_items.append(f'<itemref idref="{cid}"/>')
            safe = ec.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            paras = "".join(f"<p>{ln.strip()}</p>" for ln in safe.splitlines() if ln.strip())
            z.writestr(
                f"OEBPS/{href}",
                f'<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><body>{paras}</body></html>',
            )
        opf = (
            '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title></metadata>'
            f'<manifest>{"".join(man_items)}</manifest><spine>{"".join(spine_items)}</spine></package>'
        )
        z.writestr("OEBPS/content.opf", opf)


def _pack_one_book(spec: Dict[str, Any], out_dir: Path, opus_bitrate: str = "80k") -> Dict[str, Any]:
    t0 = time.time()
    spk_id = str(spec["speaker_id"])
    m4b_p = Path(spec["m4b"])
    ep_raw = spec.get("epub")
    epub_p = Path(ep_raw) if (ep_raw and str(ep_raw).strip()) else None
    max_hours = float(spec.get("max_hours", 7.5))
    excl = set(int(x) for x in (spec.get("exclude_chapters") or []))

    a_chaps = [c for c in read_m4b_chapters(m4b_p) if c.index not in excl]
    target_h = max_hours * 1.12  # slight headroom for alignment filtering

    selected_audio: List[AudioChapter] = []
    selected_epub: Optional[List[EpubChapter]] = None

    if epub_p is not None and epub_p.is_file():
        e_chaps = read_epub_chapters(epub_p)
        matched = match_audio_and_epub_chapters(a_chaps, e_chaps)
        if not matched:
            raise RuntimeError(f"Chapter match failed for {spk_id}: {m4b_p.name}")
        chosen = select_expressive_chapters(matched, max_hours=target_h, narrative_ratio=0.30)
        selected_audio = [ac for ac, _, _ in chosen]
        selected_epub = [ec for _, ec, _ in chosen]
    else:
        usable = [ac for ac in a_chaps if ac.duration_s >= 90.0] if len(a_chaps) >= 4 else list(a_chaps)
        total_s = sum(c.duration_s for c in usable)
        target_s = target_h * 3600.0
        if total_s > target_s and len(usable) > 2:
            step = max(1, int(round(total_s / max(target_s, 1.0))))
            picked, seen, acc_s = [], set(), 0.0
            for offset in range(step):
                for k in range(offset, len(usable), step):
                    if k in seen:
                        continue
                    seen.add(k)
                    picked.append(usable[k])
                    acc_s += usable[k].duration_s
                    if acc_s >= target_s:
                        break
                if acc_s >= target_s:
                    break
            selected_audio = sorted(picked, key=lambda c: c.index)
        else:
            selected_audio = usable

    out_mka = out_dir / f"{spk_id}.mka"
    out_epub: Optional[Path] = (out_dir / f"{spk_id}.epub") if selected_epub is not None else None

    # Transcode each selected chapter slice to transparent Opus 80k mono 48kHz & concat with exact chapters
    with tempfile.TemporaryDirectory(prefix=f"pack_{spk_id}_") as td:
        td_p = Path(td)
        seg_files: List[Path] = []
        ffmeta_lines = [";FFMETADATA1"]
        cursor_ms = 0
        for idx, ac in enumerate(selected_audio):
            seg_p = td_p / f"seg_{idx:03d}.mka"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-threads", "2",
                    "-ss", f"{ac.start_s:.3f}", "-t", f"{ac.duration_s:.3f}",
                    "-i", str(m4b_p),
                    "-vn", "-map_chapters", "-1", "-ac", "1", "-ar", "48000",
                    "-c:a", "libopus", "-b:a", opus_bitrate, "-vbr", "on", "-application", "audio",
                    str(seg_p),
                ],
                check=True,
            )
            seg_files.append(seg_p)
            # Measure exact encoded duration so chapter markers stay frame-accurate
            pr = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(seg_p)],
                capture_output=True, text=True, check=True,
            )
            dur_ms = max(1, int(round(float(pr.stdout.strip()) * 1000.0)))
            ffmeta_lines.extend(
                [
                    "[CHAPTER]",
                    "TIMEBASE=1/1000",
                    f"START={cursor_ms}",
                    f"END={cursor_ms + dur_ms}",
                    f"title=Chapter {idx + 1}",
                ]
            )
            cursor_ms += dur_ms

        concat_txt = td_p / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in seg_files) + "\n", encoding="utf-8"
        )
        meta_txt = td_p / "chapters.ffmeta"
        meta_txt.write_text("\n".join(ffmeta_lines) + "\n", encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-i", str(meta_txt), "-map", "0:a", "-map_metadata", "1", "-c", "copy",
                str(out_mka),
            ],
            check=True,
        )

    if selected_epub is not None and out_epub is not None:
        _write_trimmed_epub(selected_epub, out_epub, title=spk_id)

    # Verify packed file passes Studio HD quality gate & exact chapter matching!
    q = audit_audio_studio_quality(out_mka)
    if not q.get("studio_ok", False):
        raise RuntimeError(f"Packed {out_mka.name} failed Studio HD gate: {q}")
    if out_epub is not None:
        p_ac = read_m4b_chapters(out_mka)
        p_ec = read_epub_chapters(out_epub)
        p_m = match_audio_and_epub_chapters(p_ac, p_ec)
        if len(p_m) < max(1, int(0.85 * len(selected_audio))):
            raise RuntimeError(f"Packed EPUB mismatch for {spk_id}: matched {len(p_m)}/{len(selected_audio)}")

    orig_mb = m4b_p.stat().st_size / (1024.0 * 1024.0)
    new_mb = out_mka.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[PACK OK] {spk_id:20s} | {len(selected_audio):2d} chaps ({cursor_ms/3.6e6:4.1f}h) | "
        f"{orig_mb:6.1f} MB -> {new_mb:5.1f} MB ({orig_mb/max(new_mb,0.1):.1f}x smaller) | "
        f"BW={q['bw99_khz']}k HF8={q['hf8_pct']}% | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "speaker_id": spk_id,
        "archetype": spec.get("archetype", "narrator_neutral"),
        "m4b": str(out_mka.resolve()),
        "epub": str(out_epub.resolve()) if out_epub is not None else None,
        "max_hours": max_hours,
        "exclude_chapters": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-trim & pack multi-voice Studio HD audiobooks to Opus 80k mono .mka.")
    ap.add_argument("--in-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bitrate", default="80k")
    ap.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg workers (4 workers x 2 threads <= 25% of 32-thread CPU).")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = json.loads(args.in_manifest.read_text(encoding="utf-8"))
    t0 = time.time()
    results_map: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_pack_one_book, sp, args.out_dir, args.bitrate): sp["speaker_id"] for sp in specs}
        for fut in as_completed(futs):
            res = fut.result()
            results_map[res["speaker_id"]] = res

    ordered = [results_map[sp["speaker_id"]] for sp in specs]
    out_mf = args.out_dir / "books_manifest_packed.json"
    out_mf.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    tot_mb = sum(Path(x["m4b"]).stat().st_size for x in ordered) / (1024.0 * 1024.0)
    print(f"\n[PACK DONE] {len(ordered)} studio books packed -> {out_mf} | Total size: {tot_mb:.1f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
