//! Full-book Pure-Rust utilities (`0 VRAM`):
//!
//! 1. **EPUB Ingestion (`ingest_epub_to_chapters`)**: Extracts reading-order chapters cleanly from
//!    any DRM-free `.epub` archive (`META-INF/container.xml` -> `.opf` manifest/spine -> XHTML ->
//!    clean UTF-8 paragraphs), automatically splitting multi-chapter spine files on chapter
//!    headings and writing paired `chNN_<lang>.txt` + `book_manifest_<lang>.json`.
//! 2. **Multi-Chapter Discovery (`discover_book_chapters`)**: Pairs `chNN_en.txt` / `chNN_fr.txt`
//!    with optional audio & forced-alignment files for the `liseor book` orchestrator.
//! 3. **Chaptered `.m4b` Packaging (`generate_ffmetadata`, `package_chapters_to_m4b`)**: Computes
//!    exact millisecond WAV chapter boundaries, writes standards-compliant `FFMETADATA1` + concat
//!    list, and muxes an AAC `.m4b` audiobook with chapter markers via `ffmpeg`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use audiobook_prosody::{load_pcm_f32_le, load_wav_mono_f32};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

/// Metadata for a single extracted EPUB chapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BookChapterEntry {
    pub index: usize,
    pub chapter_id: String,
    pub title: String,
    pub filename: String,
    pub char_count: usize,
    pub word_count: usize,
}

/// Output manifest produced by [`ingest_epub_to_chapters`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BookIngestionManifest {
    pub title: String,
    pub author: String,
    pub language: String,
    pub source_epub: String,
    pub chapters: Vec<BookChapterEntry>,
}

/// Discovered inputs for a single chapter in `liseor book`.
#[derive(Debug, Clone)]
pub struct PairedChapterInputs {
    pub index: usize,
    pub chapter_id: String,
    pub en_txt: PathBuf,
    pub fr_txt: PathBuf,
    pub audio: Option<PathBuf>,
    pub aligned_json: Option<PathBuf>,
}

/// Audio entry describing one rendered chapter WAV for `.m4b` assembly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterAudioEntry {
    pub title: String,
    pub wav_path: PathBuf,
    pub duration_ms: u64,
}

/// Configuration for [`package_chapters_to_m4b`].
#[derive(Debug, Clone)]
pub struct M4bPackageConfig {
    pub title: String,
    pub author: String,
    pub bitrate: String,
    pub cover_image: Option<PathBuf>,
    /// Optional explicit path to `ffmpeg` executable (falls back to `LISEOR_FFMPEG` env var, then `ffmpeg` on `PATH`).
    pub ffmpeg_bin: Option<PathBuf>,
    pub dry_run: bool,
}

impl Default for M4bPackageConfig {
    fn default() -> Self {
        Self {
            title: "Untitled Audiobook".to_string(),
            author: "Unknown Author".to_string(),
            bitrate: "96k".to_string(),
            cover_image: None,
            ffmpeg_bin: None,
            dry_run: false,
        }
    }
}

/// Result summary from [`package_chapters_to_m4b`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M4bPackageResult {
    pub output_m4b: PathBuf,
    pub ffmetadata_path: PathBuf,
    pub concat_list_path: PathBuf,
    pub total_duration_ms: u64,
    pub chapter_count: usize,
    pub executed_ffmpeg: bool,
}

/// Metadata for one extracted chapter audio file from [`ingest_audiobook_to_chapters`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioChapterEntry {
    pub index: usize,
    pub chapter_id: String,
    pub title: String,
    pub filename: String,
    pub duration_ms: u64,
}

/// Manifest emitted by [`ingest_audiobook_to_chapters`] (`audio_manifest_<lang>.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioIngestionManifest {
    pub source: String,
    pub language: String,
    pub sample_rate: u32,
    pub chapters: Vec<AudioChapterEntry>,
}

/// Resolve `ffmpeg` executable path: explicit arg -> `LISEOR_FFMPEG` env var -> `"ffmpeg"` on `PATH`.
pub fn resolve_ffmpeg_bin(explicit: Option<&Path>) -> PathBuf {
    explicit
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os("LISEOR_FFMPEG")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| PathBuf::from("ffmpeg"))
}

/// Resolve `ffprobe` executable path from sibling of `ffmpeg_bin`, `LISEOR_FFPROBE`, or `PATH`.
pub fn resolve_ffprobe_bin(ffmpeg_bin: Option<&Path>) -> PathBuf {
    if let Some(ff) = ffmpeg_bin {
        if let Some(parent) = ff.parent() {
            let exe = if cfg!(windows) {
                "ffprobe.exe"
            } else {
                "ffprobe"
            };
            let sibling = parent.join(exe);
            if sibling.exists() {
                return sibling;
            }
        }
    }
    if let Some(env_p) = std::env::var_os("LISEOR_FFPROBE").filter(|v| !v.is_empty()) {
        return PathBuf::from(env_p);
    }
    if let Some(env_ff) = std::env::var_os("LISEOR_FFMPEG").filter(|v| !v.is_empty()) {
        let ff_p = PathBuf::from(env_ff);
        if let Some(parent) = ff_p.parent() {
            let exe = if cfg!(windows) {
                "ffprobe.exe"
            } else {
                "ffprobe"
            };
            let sibling = parent.join(exe);
            if sibling.exists() {
                return sibling;
            }
        }
    }
    PathBuf::from("ffprobe")
}

/// Decode `.wav`, raw `.f32`/`.pcm`, OR compressed audio (`.mp3`, `.m4a`, `.m4b`, `.flac`, `.ogg`,
/// `.opus`, `.aac`) directly into mono `f32` samples with optional leading `offset_ms` trim.
///
/// For compressed formats, streams `16 kHz` mono `f32le` directly from `ffmpeg` stdout (`pipe:1`)
/// with zero temporary files left on disk.
pub fn decode_audio_to_mono_f32(
    path: &Path,
    raw_f32_sr: u32,
    offset_ms: u64,
    ffmpeg_bin: Option<&Path>,
) -> Result<(Vec<f32>, u32)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "wav" {
        let (samples, sr) = load_wav_mono_f32(path)?;
        let offset_samples = ((offset_ms * sr as u64) / 1000) as usize;
        return Ok((samples[offset_samples.min(samples.len())..].to_vec(), sr));
    }
    if ext == "f32" || ext == "pcm" {
        let samples = load_pcm_f32_le(path)?;
        let offset_samples = ((offset_ms * raw_f32_sr as u64) / 1000) as usize;
        return Ok((
            samples[offset_samples.min(samples.len())..].to_vec(),
            raw_f32_sr,
        ));
    }

    let target_sr = 16_000u32;
    let ffmpeg = resolve_ffmpeg_bin(ffmpeg_bin);
    let mut cmd = Command::new(&ffmpeg);
    cmd.arg("-v").arg("error");
    if offset_ms > 0 {
        cmd.arg("-ss")
            .arg(format!("{:.3}", offset_ms as f64 / 1000.0));
    }
    cmd.arg("-i")
        .arg(path)
        .arg("-vn")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg(target_sr.to_string())
        .arg("-f")
        .arg("f32le")
        .arg("pipe:1");

    let output = cmd.output().with_context(|| {
        format!(
            "Failed to decode '{}' via `{}` (install ffmpeg or set LISEOR_FFMPEG)",
            path.display(),
            ffmpeg.display()
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ffmpeg failed decoding '{}' ({}): {}",
            path.display(),
            output.status,
            stderr.trim()
        );
    }
    let n_samples = output.stdout.len() / 4;
    let mut samples = Vec::with_capacity(n_samples);
    for chunk in output.stdout.chunks_exact(4) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((samples, target_sr))
}

#[derive(Debug, Deserialize)]
struct FfprobeChapterTags {
    title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeChapter {
    start_time: Option<String>,
    end_time: Option<String>,
    tags: Option<FfprobeChapterTags>,
}

#[derive(Debug, Deserialize)]
struct FfprobeOut {
    #[serde(default)]
    chapters: Vec<FfprobeChapter>,
}

/// Extract per-chapter `16 kHz` mono PCM WAVs (`ch01_<lang>.wav`, ...) + `audio_manifest_<lang>.json`
/// from either:
/// - a single chapter-marked `.m4b` / `.m4a` audiobook file (via `ffprobe` chapters + `ffmpeg`), OR
/// - a directory of ordered `.mp3` / `.m4a` / `.flac` / `.wav` chapter files (e.g. `001.mp3..020.mp3`).
pub fn ingest_audiobook_to_chapters(
    input: &Path,
    lang: &str,
    out_dir: &Path,
    ffmpeg_bin: Option<&Path>,
) -> Result<AudioIngestionManifest> {
    fs::create_dir_all(out_dir)?;
    let ffmpeg = resolve_ffmpeg_bin(ffmpeg_bin);
    let target_sr = 16_000u32;
    let mut entries = Vec::new();

    if input.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(input)
            .with_context(|| format!("Failed to read audio directory {}", input.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .is_some_and(|ext| {
                            matches!(
                                ext.as_str(),
                                "mp3" | "m4a" | "m4b" | "flac" | "wav" | "ogg" | "opus" | "aac"
                            )
                        })
            })
            .collect();
        files.sort();
        anyhow::ensure!(
            !files.is_empty(),
            "No audio files (.mp3/.m4a/.m4b/.flac/.wav) found in {}",
            input.display()
        );

        for (idx, src) in files.iter().enumerate() {
            let num = idx + 1;
            let chapter_id = format!("ch{num:02}");
            let filename = format!("{chapter_id}_{lang}.wav");
            let dst = out_dir.join(&filename);
            let status = Command::new(&ffmpeg)
                .args(["-v", "error", "-y", "-i"])
                .arg(src)
                .args([
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    &target_sr.to_string(),
                    "-c:a",
                    "pcm_s16le",
                ])
                .arg(&dst)
                .status()
                .with_context(|| format!("Failed to invoke `{}`", ffmpeg.display()))?;
            if !status.success() {
                bail!("ffmpeg failed converting {} ({status})", src.display());
            }
            let (samples, sr) = load_wav_mono_f32(&dst)?;
            let duration_ms = ((samples.len() as u64) * 1000) / (sr as u64).max(1);
            let title = src
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("Chapter {num}"));
            entries.push(AudioChapterEntry {
                index: num,
                chapter_id,
                title,
                filename,
                duration_ms,
            });
        }
    } else {
        let ffprobe = resolve_ffprobe_bin(ffmpeg_bin);
        let probe_out = Command::new(&ffprobe)
            .args(["-v", "quiet", "-print_format", "json", "-show_chapters"])
            .arg(input)
            .output()
            .with_context(|| {
                format!(
                    "Failed to run `{}` on {}",
                    ffprobe.display(),
                    input.display()
                )
            })?;
        if !probe_out.status.success() {
            bail!(
                "ffprobe failed on {} ({})",
                input.display(),
                probe_out.status
            );
        }
        let parsed: FfprobeOut = serde_json::from_slice(&probe_out.stdout)
            .context("Failed to parse ffprobe chapters JSON")?;

        if parsed.chapters.is_empty() {
            // Single unchaptered audiobook file: convert whole track to ch01_<lang>.wav
            let chapter_id = "ch01".to_string();
            let filename = format!("{chapter_id}_{lang}.wav");
            let dst = out_dir.join(&filename);
            let status = Command::new(&ffmpeg)
                .args(["-v", "error", "-y", "-i"])
                .arg(input)
                .args([
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    &target_sr.to_string(),
                    "-c:a",
                    "pcm_s16le",
                ])
                .arg(&dst)
                .status()?;
            if !status.success() {
                bail!("ffmpeg failed converting {} ({status})", input.display());
            }
            let (samples, sr) = load_wav_mono_f32(&dst)?;
            let duration_ms = ((samples.len() as u64) * 1000) / (sr as u64).max(1);
            entries.push(AudioChapterEntry {
                index: 1,
                chapter_id,
                title: "Full Track (no embedded chapter markers)".to_string(),
                filename,
                duration_ms,
            });
        } else {
            for (idx, ch) in parsed.chapters.iter().enumerate() {
                let start_s = ch
                    .start_time
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let end_s = ch
                    .end_time
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(start_s);
                if end_s <= start_s + 0.2 {
                    continue;
                }
                let num = entries.len() + 1;
                let chapter_id = format!("ch{num:02}");
                let filename = format!("{chapter_id}_{lang}.wav");
                let dst = out_dir.join(&filename);
                let status = Command::new(&ffmpeg)
                    .args([
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        &format!("{start_s:.3}"),
                        "-to",
                        &format!("{end_s:.3}"),
                        "-i",
                    ])
                    .arg(input)
                    .args([
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        &target_sr.to_string(),
                        "-c:a",
                        "pcm_s16le",
                    ])
                    .arg(&dst)
                    .status()?;
                if !status.success() {
                    bail!("ffmpeg failed splitting chapter {num} ({status})");
                }
                let (samples, sr) = load_wav_mono_f32(&dst)?;
                let duration_ms = ((samples.len() as u64) * 1000) / (sr as u64).max(1);
                let title = ch
                    .tags
                    .as_ref()
                    .and_then(|t| t.title.clone())
                    .filter(|t| !t.trim().is_empty())
                    .unwrap_or_else(|| format!("Chapter {num}"));
                entries.push(AudioChapterEntry {
                    index: num,
                    chapter_id,
                    title,
                    filename,
                    duration_ms,
                });
                let _ = idx;
            }
        }
    }

    let manifest = AudioIngestionManifest {
        source: input
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| input.display().to_string()),
        language: lang.to_string(),
        sample_rate: target_sr,
        chapters: entries,
    };
    fs::write(
        out_dir.join(format!("audio_manifest_{lang}.json")),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

fn read_zip_text<R: Read + std::io::Seek>(
    archive: &mut ZipArchive<R>,
    entry_path: &str,
) -> Result<String> {
    let normalized = entry_path.replace('\\', "/");
    let trimmed = normalized.trim_start_matches("./").trim_start_matches('/');
    let mut f = archive
        .by_name(trimmed)
        .with_context(|| format!("Missing EPUB entry '{trimmed}'"))?;
    let mut buf = String::new();
    f.read_to_string(&mut buf)?;
    Ok(buf)
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(pos) = tag.find(&pat) {
            let rest = &tag[pos + pat.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn find_html_open_tag_pat(lower_ascii: &str, open_pat: &str, start_from: usize) -> Option<usize> {
    let bytes = lower_ascii.as_bytes();
    let mut pos = start_from;
    while pos < lower_ascii.len() {
        let rel = lower_ascii[pos..].find(open_pat)?;
        let abs = pos + rel;
        let after = abs + open_pat.len();
        let boundary_ok = after >= bytes.len()
            || matches!(bytes[after], b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r');
        if boundary_ok {
            return Some(abs);
        }
        pos = after;
    }
    None
}

fn extract_tag_inner_text(xml: &str, tag_names: &[&str]) -> Option<String> {
    // ASCII-only lowercasing guarantees 1:1 byte-offset parity with `xml` (prevents UTF-8 panics on `İ`/`ẞ`/`K`).
    let lower = xml.to_ascii_lowercase();
    for name in tag_names {
        let open_pat = format!("<{name}");
        let close_pat = format!("</{name}>");
        if let Some(start) = find_html_open_tag_pat(&lower, &open_pat, 0) {
            if let Some(gt_rel) = lower[start..].find('>') {
                if lower[start..start + gt_rel].trim_end().ends_with('/') {
                    continue;
                }
                let content_start = start + gt_rel + 1;
                if let Some(end_rel) = lower[content_start..].find(&close_pat) {
                    let raw = &xml[content_start..content_start + end_rel];
                    let clean =
                        collapse_inline_whitespace(&decode_html_entities(&strip_html_tags(raw)));
                    if !clean.is_empty() {
                        return Some(clean);
                    }
                }
            }
        }
    }
    None
}

fn strip_tag_block(html: &str, tag_name: &str) -> String {
    let open_pat = format!("<{tag_name}");
    let close_pat = format!("</{tag_name}>");
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;
    let lower = html.to_ascii_lowercase();
    while cursor < html.len() {
        if let Some(start) = find_html_open_tag_pat(&lower, &open_pat, cursor) {
            out.push_str(&html[cursor..start]);
            if let Some(gt_rel) = lower[start..].find('>') {
                // Self-closing `<script src="..."/>` / `<style/>` must NOT swallow body until a later closing tag!
                if lower[start..start + gt_rel].trim_end().ends_with('/') {
                    cursor = start + gt_rel + 1;
                    continue;
                }
                if let Some(end_rel) = lower[start + gt_rel + 1..].find(&close_pat) {
                    cursor = start + gt_rel + 1 + end_rel + close_pat.len();
                } else {
                    // Unclosed tag: skip opening tag only instead of truncating the remainder of the document.
                    cursor = start + gt_rel + 1;
                }
            } else {
                break;
            }
        } else {
            out.push_str(&html[cursor..]);
            break;
        }
    }
    out
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i + 1..].find(';') {
                if semi_rel <= 12 {
                    let entity = &s[i + 1..i + 1 + semi_rel];
                    let decoded: Option<String> = if let Some(hex) = entity
                        .strip_prefix("#x")
                        .or_else(|| entity.strip_prefix("#X"))
                    {
                        u32::from_str_radix(hex, 16)
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string())
                    } else if let Some(dec) = entity.strip_prefix('#') {
                        dec.parse::<u32>()
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string())
                    } else {
                        match entity {
                            "nbsp" | "thinsp" | "ensp" | "emsp" => Some(" ".to_string()),
                            "amp" => Some("&".to_string()),
                            "lt" => Some("<".to_string()),
                            "gt" => Some(">".to_string()),
                            "quot" => Some("\"".to_string()),
                            "apos" => Some("'".to_string()),
                            "rsquo" | "lsquo" => Some("’".to_string()),
                            "ldquo" => Some("“".to_string()),
                            "rdquo" => Some("”".to_string()),
                            "laquo" => Some("«".to_string()),
                            "raquo" => Some("»".to_string()),
                            "mdash" => Some("—".to_string()),
                            "ndash" => Some("–".to_string()),
                            "hellip" => Some("…".to_string()),
                            "deg" => Some("°".to_string()),
                            "times" => Some("×".to_string()),
                            "eacute" => Some("é".to_string()),
                            "egrave" => Some("è".to_string()),
                            "ecirc" => Some("ê".to_string()),
                            "euml" => Some("ë".to_string()),
                            "agrave" => Some("à".to_string()),
                            "acirc" => Some("â".to_string()),
                            "icirc" => Some("î".to_string()),
                            "iuml" => Some("ï".to_string()),
                            "ocirc" => Some("ô".to_string()),
                            "ugrave" => Some("ù".to_string()),
                            "ucirc" => Some("û".to_string()),
                            "ccedil" => Some("ç".to_string()),
                            "oelig" => Some("œ".to_string()),
                            "OElig" => Some("Œ".to_string()),
                            "Eacute" => Some("É".to_string()),
                            "Egrave" => Some("È".to_string()),
                            "Agrave" => Some("À".to_string()),
                            "Ccedil" => Some("Ç".to_string()),
                            _ => None,
                        }
                    };
                    if let Some(rep) = decoded {
                        out.push_str(&rep);
                        i += semi_rel + 2;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn collapse_inline_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_italic_span_tag(tag: &str) -> bool {
    if let Some(class_val) = extract_xml_attr(tag, "class") {
        for tok in class_val.split_whitespace() {
            let low = tok.to_ascii_lowercase();
            if matches!(low.as_str(), "it" | "i" | "em") || low.contains("ital") {
                return true;
            }
        }
    }
    if let Some(style_val) = extract_xml_attr(tag, "style") {
        let low = style_val.to_ascii_lowercase();
        if low.contains("font-style") && (low.contains("italic") || low.contains("oblique")) {
            return true;
        }
    }
    false
}

fn clean_inline_italic_markers(s: &str) -> String {
    let mut out = s.to_string();
    loop {
        let next = out
            .replace("<i></i>", "")
            .replace("<i> </i>", " ")
            .replace("</i><i>", "")
            .replace("</i> <i>", " ")
            .replace("<i> ", " <i>")
            .replace(" </i>", "</i> ");
        if next == out {
            break;
        }
        out = next;
    }
    collapse_inline_whitespace(&out)
}

/// Convert an EPUB XHTML document into clean double-newline-separated UTF-8 paragraphs,
/// preserving semantic italics (`<i>`, `<em>`, `<span class="It">`, `font-style:italic`) as
/// canonical `<i>...</i>` markers so downstream DAG parsing detects `InternalMonologue`.
pub fn xhtml_to_plain_paragraphs(xhtml: &str) -> (Option<String>, String) {
    let title = extract_tag_inner_text(xhtml, &["h1", "h2", "h3", "title"]);
    let mut s = strip_tag_block(xhtml, "head");
    s = strip_tag_block(&s, "script");
    s = strip_tag_block(&s, "style");

    // Mark block-level boundaries and preserve semantic italics before stripping remaining tags.
    // Container-level italics (`<div class="italic">`, `<blockquote class="italic">`) are tracked
    // independently so multi-paragraph italic blocks reopen `<i>` on every inner `<p>` (rust-perf-reviewer #6).
    let mut with_breaks = String::with_capacity(s.len() + 256);
    let mut idx = 0usize;
    let mut italic_depth: usize = 0;
    let mut span_italic_stack: Vec<bool> = Vec::new();
    let mut container_italic_stack: Vec<bool> = Vec::new();
    let mut container_italic_count: usize = 0;
    while idx < s.len() {
        if s.as_bytes()[idx] == b'<' {
            if let Some(gt_rel) = s[idx..].find('>') {
                let tag = &s[idx + 1..idx + gt_rel];
                let tag_trim = tag.trim();
                let is_self_closing = tag_trim.ends_with('/');
                let tag_l = tag_trim.to_ascii_lowercase();
                let tag_name = tag_l
                    .trim_start_matches('/')
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("");
                let is_closing = tag_l.starts_with('/');

                let is_block = matches!(
                    (is_closing, tag_name),
                    (
                        true,
                        "p" | "div" | "h1" | "h2" | "h3" | "h4" | "li" | "dt" | "dd" | "blockquote"
                    ) | (false, "br")
                );
                if is_block {
                    if is_closing && matches!(tag_name, "div" | "blockquote") {
                        if let Some(was_it) = container_italic_stack.pop() {
                            if was_it {
                                container_italic_count = container_italic_count.saturating_sub(1);
                            }
                        }
                    }
                    if italic_depth > 0 {
                        with_breaks.push_str("</i>");
                        italic_depth = 0;
                        span_italic_stack.clear();
                    }
                    with_breaks.push_str("\n\n");
                    // Reopen `<i>` when still inside an italic `<div>` / `<blockquote>` container
                    if container_italic_count > 0 {
                        with_breaks.push_str("<i>");
                        italic_depth = container_italic_count;
                    }
                } else if !is_self_closing {
                    match (is_closing, tag_name) {
                        (false, "div" | "blockquote") => {
                            let is_it = is_italic_span_tag(tag_trim);
                            container_italic_stack.push(is_it);
                            if is_it {
                                container_italic_count += 1;
                                if italic_depth == 0 {
                                    with_breaks.push_str("<i>");
                                }
                                italic_depth += 1;
                            }
                        }
                        (false, "p") => {
                            // Preserve paragraph-level EPUB italics (`<p class="It">`, `<p style="font-style:italic">`)
                            if is_italic_span_tag(tag_trim) {
                                if italic_depth == 0 {
                                    with_breaks.push_str("<i>");
                                }
                                italic_depth += 1;
                            }
                        }
                        (false, "i" | "em") => {
                            if italic_depth == 0 {
                                with_breaks.push_str("<i>");
                            }
                            italic_depth += 1;
                        }
                        (true, "i" | "em") => {
                            if italic_depth > 0 {
                                italic_depth -= 1;
                                if italic_depth == 0 {
                                    with_breaks.push_str("</i>");
                                }
                            }
                        }
                        (false, "span") => {
                            let is_it = is_italic_span_tag(tag_trim);
                            span_italic_stack.push(is_it);
                            if is_it {
                                if italic_depth == 0 {
                                    with_breaks.push_str("<i>");
                                }
                                italic_depth += 1;
                            }
                        }
                        (true, "span") => {
                            if let Some(was_it) = span_italic_stack.pop() {
                                if was_it && italic_depth > 0 {
                                    italic_depth -= 1;
                                    if italic_depth == 0 {
                                        with_breaks.push_str("</i>");
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                idx += gt_rel + 1;
                continue;
            }
        }
        let ch = s[idx..].chars().next().unwrap();
        with_breaks.push(ch);
        idx += ch.len_utf8();
    }
    if italic_depth > 0 {
        with_breaks.push_str("</i>");
    }

    let decoded = decode_html_entities(&with_breaks).replace('\u{00A0}', " ");
    let mut paragraphs = Vec::new();
    for raw_para in decoded.split("\n\n") {
        let clean = clean_inline_italic_markers(raw_para);
        if !clean.is_empty() {
            paragraphs.push(clean);
        }
    }
    (title, paragraphs.join("\n\n"))
}

fn is_chapter_heading_line(line: &str) -> bool {
    let stripped = crate::parser::strip_italic_tags(line);
    let t = stripped.trim();
    if t.is_empty() || t.chars().count() > 140 {
        return false;
    }
    let up = t.to_uppercase();
    if (up.starts_with("CHAPITRE ")
        || up.starts_with("CHAPTER ")
        || up.starts_with("PROLOGUE")
        || up.starts_with("EPILOGUE")
        || up.starts_with("ÉPILOGUE"))
        && !up.contains("TABLE ")
    {
        return true;
    }
    // Roman-numeral chapter heading (e.g. `IV Un peu d'algèbre`, `XII — Paysages lunaires`, or bare `XIV`)
    let mut toks = t.split_whitespace();
    if let Some(first) = toks.next() {
        let stem = first.trim_end_matches(['.', ':', '—', '–', '-']);
        if let Some(rv) = crate::normalize_fr::parse_roman_numeral(stem) {
            if rv <= 80 {
                // Reject sentences like `I was at home.` (English pronoun `I` followed by lowercase verb)
                return match toks.next() {
                    None => true,
                    Some(second) => {
                        let first_ch = second.chars().next();
                        let starts_upper_or_dash = first_ch
                            .is_some_and(|c| c.is_uppercase() || matches!(c, '—' | '–' | '-'));
                        let ends_sentence =
                            t.ends_with('.') || t.ends_with('?') || t.ends_with('!');
                        starts_upper_or_dash && !ends_sentence
                    }
                };
            }
        }
    }
    false
}

fn is_editorial_boilerplate(text: &str) -> bool {
    let l = text.to_lowercase();
    l.contains("project gutenberg license")
        || l.contains("start of the project gutenberg")
        || l.contains("end of the project gutenberg")
        || l.starts_with("table des matières")
        || l.starts_with("table of contents")
        || l.starts_with("contents\n")
}

fn split_multi_chapter_text(
    doc_title: Option<String>,
    text: &str,
    min_chars: usize,
) -> Vec<(String, String)> {
    let paras: Vec<&str> = text
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .collect();
    let heading_indices: Vec<usize> = paras
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| is_chapter_heading_line(p).then_some(idx))
        .collect();

    if !heading_indices.is_empty() {
        let mut chapters = Vec::new();
        for (h_i, &start_p) in heading_indices.iter().enumerate() {
            let end_p = if h_i + 1 < heading_indices.len() {
                heading_indices[h_i + 1]
            } else {
                paras.len()
            };
            let title = paras[start_p].trim().to_string();
            let body = paras[start_p..end_p].join("\n\n");
            if body.chars().count() >= min_chars && !is_editorial_boilerplate(&body) {
                chapters.push((title, body));
            }
        }
        if !chapters.is_empty() {
            return chapters;
        }
    }

    if text.chars().count() >= min_chars && !is_editorial_boilerplate(text) {
        let title = doc_title
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| {
                paras
                    .first()
                    .map(|p| p.chars().take(60).collect::<String>())
                    .unwrap_or_else(|| "Chapter".to_string())
            });
        vec![(title, text.to_string())]
    } else {
        Vec::new()
    }
}

/// Extract clean per-chapter UTF-8 plain text files (`ch01_<lang>.txt`, ...) from any DRM-free `.epub`.
pub fn ingest_epub_to_chapters(
    epub_path: &Path,
    lang: &str,
    out_dir: &Path,
    min_chars: usize,
) -> Result<BookIngestionManifest> {
    let file = File::open(epub_path)
        .with_context(|| format!("Failed to open EPUB {}", epub_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .with_context(|| format!("Invalid EPUB zip archive {}", epub_path.display()))?;

    let container_xml = read_zip_text(&mut archive, "META-INF/container.xml")?;
    let opf_path = extract_xml_attr(&container_xml, "full-path")
        .context("Missing full-path attribute in META-INF/container.xml")?;
    let opf_xml = read_zip_text(&mut archive, &opf_path)?;
    let opf_dir = Path::new(&opf_path)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();

    let book_title = extract_tag_inner_text(&opf_xml, &["dc:title", "title"])
        .unwrap_or_else(|| "Untitled Book".to_string());
    let book_author = extract_tag_inner_text(&opf_xml, &["dc:creator", "creator"])
        .unwrap_or_else(|| "Unknown Author".to_string());

    // Parse `<item id="..." href="..." media-type="..."/>` manifest entries
    let mut manifest: HashMap<String, (String, String)> = HashMap::new();
    for seg in opf_xml.split("<item") {
        let Some(end) = seg.find('>') else { continue };
        let tag = &seg[..end];
        if let (Some(id), Some(href)) = (extract_xml_attr(tag, "id"), extract_xml_attr(tag, "href"))
        {
            let mt = extract_xml_attr(tag, "media-type").unwrap_or_default();
            manifest.insert(id, (href, mt));
        }
    }

    // Parse `<itemref idref="..."/>` spine order
    let mut spine_ids = Vec::new();
    for seg in opf_xml.split("<itemref") {
        let Some(end) = seg.find('>') else { continue };
        let tag = &seg[..end];
        if let Some(idref) = extract_xml_attr(tag, "idref") {
            spine_ids.push(idref);
        }
    }
    anyhow::ensure!(
        !spine_ids.is_empty(),
        "No <spine> items found in {opf_path}"
    );

    fs::create_dir_all(out_dir)?;
    let mut raw_chapters: Vec<(String, String)> = Vec::new();

    for idref in spine_ids {
        let Some((href, media_type)) = manifest.get(&idref) else {
            continue;
        };
        if !media_type.contains("html")
            && !href.ends_with(".xhtml")
            && !href.ends_with(".html")
            && !href.ends_with(".htm")
        {
            continue;
        }
        let zip_entry = if opf_dir.is_empty() {
            href.clone()
        } else {
            format!("{opf_dir}/{href}")
        };
        let Ok(xhtml) = read_zip_text(&mut archive, &zip_entry) else {
            continue;
        };
        let (doc_title, plain) = xhtml_to_plain_paragraphs(&xhtml);
        raw_chapters.extend(split_multi_chapter_text(doc_title, &plain, min_chars));
    }

    let mut entries = Vec::with_capacity(raw_chapters.len());
    for (idx, (title, body)) in raw_chapters.into_iter().enumerate() {
        let num = idx + 1;
        let chapter_id = format!("ch{num:02}");
        let filename = format!("{chapter_id}_{lang}.txt");
        let out_path = out_dir.join(&filename);
        fs::write(&out_path, format!("{body}\n"))?;
        entries.push(BookChapterEntry {
            index: num,
            chapter_id,
            title,
            filename,
            char_count: body.chars().count(),
            word_count: body.split_whitespace().count(),
        });
    }

    let manifest_out = BookIngestionManifest {
        title: book_title,
        author: book_author,
        language: lang.to_string(),
        source_epub: epub_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        chapters: entries,
    };
    fs::write(
        out_dir.join(format!("book_manifest_{lang}.json")),
        serde_json::to_string_pretty(&manifest_out)?,
    )?;
    Ok(manifest_out)
}

/// Discover paired `chNN_en.txt` / `chNN_fr.txt` chapter files (+ optional audio & aligned JSONs).
pub fn discover_book_chapters(
    chapters_dir: &Path,
    audio_dir: Option<&Path>,
    aligned_dir: Option<&Path>,
) -> Result<Vec<PairedChapterInputs>> {
    let mut en_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(chapters_dir)
        .with_context(|| format!("Failed to read {}", chapters_dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(stem) = name.strip_suffix("_en.txt") {
            en_files.push((stem.to_string(), entry.path()));
        }
    }
    en_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::new();
    for (idx, (chapter_id, en_txt)) in en_files.into_iter().enumerate() {
        let fr_txt = chapters_dir.join(format!("{chapter_id}_fr.txt"));
        if !fr_txt.exists() {
            continue;
        }
        let audio = audio_dir.and_then(|dir| {
            [
                dir.join(format!("{chapter_id}_en.wav")),
                dir.join(format!("{chapter_id}.wav")),
                dir.join(format!("{chapter_id}_en.16k.f32")),
                dir.join(format!("{chapter_id}.16k.f32")),
                dir.join(format!("{chapter_id}_en.mp3")),
                dir.join(format!("{chapter_id}.mp3")),
                dir.join(format!("{chapter_id}_en.m4a")),
                dir.join(format!("{chapter_id}.m4a")),
                dir.join(format!("{chapter_id}_en.m4b")),
                dir.join(format!("{chapter_id}.m4b")),
                dir.join(format!("{chapter_id}_en.flac")),
                dir.join(format!("{chapter_id}.flac")),
            ]
            .into_iter()
            .find(|p| p.exists())
        });
        let aligned_json = aligned_dir.and_then(|dir| {
            [
                dir.join(format!("{chapter_id}_aligned.json")),
                dir.join(format!("{chapter_id}.json")),
            ]
            .into_iter()
            .find(|p| p.exists())
        });
        out.push(PairedChapterInputs {
            index: idx + 1,
            chapter_id,
            en_txt,
            fr_txt,
            audio,
            aligned_json,
        });
    }
    Ok(out)
}

fn escape_ffmetadata(val: &str) -> String {
    val.replace('\\', "\\\\")
        .replace('=', "\\=")
        .replace(';', "\\;")
        .replace('#', "\\#")
        .replace('\n', " ")
}

/// Generate standards-compliant `FFMETADATA1` text with millisecond `[CHAPTER]` markers.
pub fn generate_ffmetadata(title: &str, author: &str, chapters: &[ChapterAudioEntry]) -> String {
    let mut out = String::new();
    out.push_str(";FFMETADATA1\n");
    out.push_str(&format!("title={}\n", escape_ffmetadata(title)));
    out.push_str(&format!("artist={}\n", escape_ffmetadata(author)));
    out.push_str(&format!("album={}\n", escape_ffmetadata(title)));
    out.push_str("genre=Audiobook\n");

    let mut cursor_ms = 0u64;
    for ch in chapters {
        let end_ms = cursor_ms.saturating_add(ch.duration_ms);
        out.push_str("\n[CHAPTER]\n");
        out.push_str("TIMEBASE=1/1000\n");
        out.push_str(&format!("START={cursor_ms}\n"));
        out.push_str(&format!("END={end_ms}\n"));
        out.push_str(&format!("title={}\n", escape_ffmetadata(&ch.title)));
        cursor_ms = end_ms;
    }
    out
}

fn format_ffmpeg_concat_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/").replace('\'', "'\\''")
}

/// Measure exact chapter WAV durations, emit `ffmetadata.txt` + `ffmpeg_concat.txt`, and optionally
/// mux all chapter WAVs into a single chapter-marked AAC `.m4b` audiobook via `ffmpeg`.
pub fn package_chapters_to_m4b(
    chapter_wavs: &[(String, PathBuf)],
    out_m4b: &Path,
    cfg: &M4bPackageConfig,
) -> Result<M4bPackageResult> {
    anyhow::ensure!(
        !chapter_wavs.is_empty(),
        "At least one chapter WAV is required for .m4b packaging"
    );

    let mut entries = Vec::with_capacity(chapter_wavs.len());
    let mut total_duration_ms = 0u64;
    for (title, wav_path) in chapter_wavs {
        let (samples, sr) = load_wav_mono_f32(wav_path)
            .with_context(|| format!("Failed to read chapter WAV {}", wav_path.display()))?;
        let dur_ms = ((samples.len() as u64) * 1000) / (sr as u64).max(1);
        total_duration_ms = total_duration_ms.saturating_add(dur_ms);
        entries.push(ChapterAudioEntry {
            title: title.clone(),
            wav_path: wav_path.clone(),
            duration_ms: dur_ms,
        });
    }

    let out_dir = out_m4b.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(out_dir)?;

    let ffmetadata_path = out_dir.join("ffmetadata.txt");
    let concat_list_path = out_dir.join("ffmpeg_concat.txt");

    let meta_txt = generate_ffmetadata(&cfg.title, &cfg.author, &entries);
    fs::write(&ffmetadata_path, meta_txt)?;

    let mut concat_txt = String::new();
    for e in &entries {
        let abs = fs::canonicalize(&e.wav_path).unwrap_or_else(|_| e.wav_path.clone());
        let escaped = format_ffmpeg_concat_path(&abs);
        concat_txt.push_str(&format!("file '{escaped}'\n"));
    }
    fs::write(&concat_list_path, concat_txt)?;

    let mut executed_ffmpeg = false;
    if !cfg.dry_run {
        let ffmpeg_exe = resolve_ffmpeg_bin(cfg.ffmpeg_bin.as_deref());
        let mut cmd = Command::new(&ffmpeg_exe);
        cmd.arg("-y")
            .arg("-f")
            .arg("concat")
            .arg("-safe")
            .arg("0")
            .arg("-i")
            .arg(&concat_list_path)
            .arg("-i")
            .arg(&ffmetadata_path);

        if let Some(ref cover) = cfg.cover_image {
            cmd.arg("-i")
                .arg(cover)
                .arg("-map")
                .arg("0:a")
                .arg("-map")
                .arg("2:v")
                .arg("-c:v")
                .arg("copy")
                .arg("-disposition:v")
                .arg("attached_pic");
        } else {
            cmd.arg("-map").arg("0:a");
        }

        cmd.arg("-map_metadata")
            .arg("1")
            .arg("-c:a")
            .arg("aac")
            .arg("-b:a")
            .arg(&cfg.bitrate)
            .arg("-movflags")
            .arg("+faststart")
            .arg(out_m4b);

        let status = cmd
            .status()
            .context("Failed to execute `ffmpeg` (install ffmpeg or pass --dry-run)")?;
        if !status.success() {
            bail!("ffmpeg exited with status {status}");
        }
        executed_ffmpeg = true;
    }

    Ok(M4bPackageResult {
        output_m4b: out_m4b.to_path_buf(),
        ffmetadata_path,
        concat_list_path,
        total_duration_ms,
        chapter_count: entries.len(),
        executed_ffmpeg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xhtml_extractor_decodes_french_entities_and_splits_chapters() {
        let xhtml = r#"<html><head><title>Test</title><style>p{color:red}</style></head><body>
            <h2>CHAPITRE I</h2>
            <p>C&rsquo;est &laquo;&nbsp;l&rsquo;&oelig;uvre&nbsp;&raquo; de M. Barbicane &mdash; &eacute;tonnante !</p>
            <p>Deuxi&egrave;me paragraphe assez long pour d&eacute;passer le seuil minimal de test unitaire.</p>
            <h2>CHAPITRE II</h2>
            <p>Autre chapitre avec des entit&#233;s num&#xE9;riques et une suite narrative suffisante.</p>
        </body></html>"#;

        let (title, plain) = xhtml_to_plain_paragraphs(xhtml);
        assert_eq!(title.as_deref(), Some("CHAPITRE I"));
        assert!(plain.contains("C’est « l’œuvre » de M. Barbicane — étonnante !"));
        assert!(plain.contains("entités numériques"));
        let split = split_multi_chapter_text(title, &plain, 40);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].0, "CHAPITRE I");
        assert_eq!(split[1].0, "CHAPITRE II");

        // Bare Roman headings (like Project Gutenberg FR Jules Verne) must split cleanly,
        // while English pronoun `"I was at home."` must never trigger a chapter split.
        assert!(is_chapter_heading_line("IV Un peu d'algèbre"));
        assert!(is_chapter_heading_line(
            "I De dix heures vingt à dix heures quarante-sept"
        ));
        assert!(!is_chapter_heading_line(
            "I was at home at that hour and writing in my study."
        ));
    }

    #[test]
    fn generates_valid_ffmetadata_with_exact_chapter_timestamps() {
        let chapters = vec![
            ChapterAudioEntry {
                title: "Chapitre 1 — L'arrivée".to_string(),
                wav_path: PathBuf::from("ch01.wav"),
                duration_ms: 120_500,
            },
            ChapterAudioEntry {
                title: "Chapitre 2 ; Le cylindre = Mars".to_string(),
                wav_path: PathBuf::from("ch02.wav"),
                duration_ms: 245_000,
            },
        ];
        let meta = generate_ffmetadata("La Guerre des Mondes", "H. G. Wells", &chapters);
        assert!(meta.starts_with(";FFMETADATA1\n"));
        assert!(meta.contains("START=0\nEND=120500\ntitle=Chapitre 1 — L'arrivée"));
        assert!(
            meta.contains("START=120500\nEND=365500\ntitle=Chapitre 2 \\; Le cylindre \\= Mars")
        );
        assert_eq!(
            format_ffmpeg_concat_path(Path::new(r"\\?\C:\Users\alice\d'or\ch01.wav")),
            "C:/Users/alice/d'\\''or/ch01.wav"
        );
    }

    #[test]
    fn xhtml_extractor_preserves_epub_italics_as_canonical_tags() {
        let xhtml = r#"<html><body>
            <p class="Courant">— Pitié ! <span class="It">(« Pitié », j’en ai assez.)</span> Écoutez-moi !</p>
            <p class="Courant">Un mot <span class="normal">normal</span> et <span style="font-style: italic;">une pensée interne entière.</span></p>
            <p><em>Autre pensée en em.</em></p>
        </body></html>"#;
        let (_, plain) = xhtml_to_plain_paragraphs(xhtml);
        assert!(
            plain.contains("<i>(« Pitié », j’en ai assez.)</i>"),
            "span class=It must survive as <i>...</i>: {plain}"
        );
        assert!(
            plain.contains("<i>une pensée interne entière.</i>"),
            "inline style italic must survive: {plain}"
        );
        assert!(plain.contains("<i>Autre pensée en em.</i>"));
        assert!(!plain.contains("<span"));
    }

    #[test]
    fn xhtml_extractor_preserves_header_paragraph_italics_and_turkish_unicode() {
        // CRIT-09: `<header>` must NOT be stripped as `<head>`!
        // HIGH-14: `<p class="It">` / `<div class="italic">` must preserve `<i>...</i>`!
        // Also tests non-ASCII byte-expanding lowercase chars (`İ`, `ẞ`) without panicking.
        let xhtml = r#"<html><head><title>Ignored</title></head><body>
            <script src="a.js"/>
            <header><h1>CHAPITRE I — İstanbul</h1></header>
            <p class="It">Quelle étrange nuit dans la citadelle.</p>
            <div class="italic"><p>Pensée un dans le bloc.</p><p>Pensée deux dans le bloc.</p></div>
            <p>Texte normal avec ẞ.</p>
            <script>ignored();</script>
        </body></html>"#;
        let (_title, plain) = xhtml_to_plain_paragraphs(xhtml);
        assert!(
            plain.contains("CHAPITRE I — İstanbul"),
            "<header> content must survive self-closing <script/> and xhtml extraction: {plain}"
        );
        assert!(
            plain.contains("<i>Quelle étrange nuit dans la citadelle.</i>"),
            "<p class=\"It\"> must preserve italic tags: {plain}"
        );
        assert!(
            plain.contains("<i>Pensée un dans le bloc.</i>")
                && plain.contains("<i>Pensée deux dans le bloc.</i>"),
            "multi-paragraph <div class=\"italic\"> must preserve italic tags on EVERY paragraph: {plain}"
        );
        assert!(plain.contains("Texte normal avec ẞ."));
        assert!(!plain.contains("ignored"));
    }
}
