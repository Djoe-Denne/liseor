"""Targeted Low-Confidence LLM Reconciliation for Speaker Attribution & Prosody/Emotion.

Follows the Zero-LLM-first 3-tier escalation consensus:
  - Tier 1: Deterministic Rust DAG + Classical ML EN->FR prosody translator handles ~50-60%
    of a novel cleanly at 0 token cost.
  - Tier 2: Dual-axis calibrated confidence (`min(attribution_conf, prosody_conf)`) isolates
    ONLY genuinely ambiguous/conflicting blocks (`red`, typically ~13-18% of a book, or `red+orange`).
  - Tier 3 (this module): Groups nearby flagged blocks into deduplicated `+-3`-block scene
    windows together with the compact `CastBible` roster and calls a structured-JSON LLM
    (Gemini API via `x-goog-api-key` header, local OpenAI-compatible Ollama/vLLM, or offline
    `MockReconcileClient`) to reconcile `speaker_id`, `segment_kind`, `emotion`, and `vocal_mode`.

Safety & audit guarantees:
  - API keys are NEVER placed in URLs or leaked in exception/UI messages.
  - Never overwrites human-validated blocks (`reviewed == True`).
  - Strictly enforces canonical ASCII-slug `CastBible` IDs, `SEGMENT_KINDS`, `EMOTION_AXES`,
    `VOCAL_MODE_AXES`, and the Glokta Rule (`internal_monologue` suppresses `shout`/`gravel`).
  - Records a reversible `llm_audit` diff and returns exact `reconciled_block_ids` from THIS call.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import unicodedata
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple

from .config import EMOTION_AXES, SEGMENT_KINDS, VOCAL_MODE_AXES

_VALID_SEG = frozenset(s.lower() for s in SEGMENT_KINDS)
_VALID_EMO = frozenset(e.lower() for e in EMOTION_AXES)
_VALID_MODE = frozenset(m.lower() for m in VOCAL_MODE_AXES)
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_SAFE_GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _slugify(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text or "").strip().lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:48]


def _scrub_secret(msg: str, secret: str) -> str:
    out = re.sub(r"([?&]key=)[^&\s'\"<>]+", r"\1[REDACTED]", str(msg))
    if secret and len(secret) >= 4:
        out = out.replace(secret, "[REDACTED]")
    return out


def normalize_cast_bible_characters(raw_cast: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize a Rust `BookCastBible` / `cast_vocal_sheets.json` or `ChapterDag.characters` list.

    Produces canonical ASCII-slug IDs matching `StudioProjectStore.update_block()` and merges
    disjoint aliases cleanly when the same character appears in both `BookCastBible` and `ChapterDag`.
    """
    if not raw_cast:
        return []
    entries = raw_cast.get("characters") if isinstance(raw_cast, dict) else raw_cast
    if not isinstance(entries, list):
        return []
    out: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("character_id") or item.get("id") or "").strip()
        cname = str(item.get("canonical_name") or raw_id).strip()
        cid = _slugify(raw_id) or _slugify(cname)
        if not cid:
            continue
        aliases_in = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
        if raw_id and raw_id.lower() != cid and raw_id not in aliases_in:
            aliases_in.append(raw_id)
        anat = item.get("anatomy") if isinstance(item.get("anatomy"), dict) else {}
        gender = str(anat.get("gender") or item.get("gender") or item.get("gender_hint") or "unknown").strip().lower()
        role = str(item.get("social_role") or item.get("role_summary") or "").strip()

        if cid in by_id:
            existing = by_id[cid]
            seen_al = {a.lower() for a in existing["aliases"]}
            for al in aliases_in:
                if al.lower() not in seen_al and al.lower() != existing["canonical_name"].lower():
                    existing["aliases"].append(al)
                    seen_al.add(al.lower())
            if existing["gender"] in ("", "unknown") and gender not in ("", "unknown"):
                existing["gender"] = gender
            if not existing["role_summary"] and role:
                existing["role_summary"] = role
            continue

        entry = {
            "id": cid,
            "canonical_name": cname or cid,
            "aliases": list(dict.fromkeys(aliases_in)),
            "gender": gender or "unknown",
            "role_summary": role,
        }
        by_id[cid] = entry
        out.append(entry)
    return out


def build_alias_lookup(characters: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Map canonical IDs, names, and unambiguous aliases to canonical `id` (strict precedence, no empty keys)."""
    lut: Dict[str, str] = {"narrator": "narrator", "narrateur": "narrator", "unknown": "unknown"}
    # Pass 1: canonical IDs always win
    for ch in characters:
        cid = _slugify(str(ch.get("id") or ""))
        if cid and cid not in ("narrator", "unknown"):
            lut[cid] = cid
    # Pass 2: canonical names (never overwrite reserved keys or another character's canonical ID)
    for ch in characters:
        cid = _slugify(str(ch.get("id") or ""))
        if not cid:
            continue
        cname = str(ch.get("canonical_name") or "").strip().lower()
        if cname:
            lut.setdefault(cname, cid)
            cslug = _slugify(cname)
            if cslug:
                lut.setdefault(cslug, cid)
    # Pass 3: aliases (skip empty slugs and ambiguous aliases shared by multiple characters)
    alias_owners: Dict[str, Set[str]] = {}
    for ch in characters:
        cid = _slugify(str(ch.get("id") or ""))
        if not cid:
            continue
        for al in ch.get("aliases") or []:
            als = str(al).strip().lower()
            if als:
                alias_owners.setdefault(als, set()).add(cid)
            aslug = _slugify(als)
            if aslug:
                alias_owners.setdefault(aslug, set()).add(cid)
    for key, owners in alias_owners.items():
        if len(owners) == 1:
            lut.setdefault(key, next(iter(owners)))
    return lut


@dataclass
class EscalationBatch:
    """One deduplicated scene window containing flagged target blocks plus read-only context."""

    batch_index: int
    window_indices: List[int]
    target_indices: List[int]
    target_block_ids: List[str]
    est_input_tokens: int
    est_output_tokens: int


def build_escalation_windows(
    blocks: Sequence[Dict[str, Any]],
    *,
    target_bands: Sequence[str] = ("red",),
    only_attribution_issues: bool = False,
    include_all_dialogues: bool = False,
    context_radius: int = 3,
    max_targets_per_batch: int = 30,
) -> List[EscalationBatch]:
    """Group low-confidence (or all dialogue) non-reviewed blocks into deduplicated `+-context_radius` batches."""
    band_set = {str(b).strip().lower() for b in target_bands}
    n = len(blocks)
    flagged: List[int] = []
    for i, blk in enumerate(blocks):
        if blk.get("reviewed"):
            continue
        if include_all_dialogues and str(blk.get("segment_kind") or "").strip().lower() in ("dialogue", "internal_monologue"):
            flagged.append(i)
            continue
        if only_attribution_issues:
            ab = str(blk.get("attribution_band") or blk.get("confidence_band") or "green").lower()
            if ab in band_set:
                flagged.append(i)
        else:
            cb = str(blk.get("confidence_band") or "green").lower()
            if cb in band_set:
                flagged.append(i)

    if not flagged:
        return []

    batches: List[EscalationBatch] = []
    cur_targets: List[int] = []
    cur_lo = -1
    cur_hi = -1

    def _flush() -> None:
        if not cur_targets:
            return
        win_idxs = list(range(cur_lo, cur_hi + 1))
        chars = sum(len(str(blocks[k].get("text") or "")) + len(str(blocks[k].get("en_text") or "")) for k in win_idxs)
        batches.append(
            EscalationBatch(
                batch_index=len(batches),
                window_indices=win_idxs,
                target_indices=list(cur_targets),
                target_block_ids=[str(blocks[k]["block_id"]) for k in cur_targets],
                est_input_tokens=max(120, chars // 4 + 280),
                est_output_tokens=len(cur_targets) * 45,
            )
        )

    for idx in flagged:
        lo = max(0, idx - context_radius)
        hi = min(n - 1, idx + context_radius)
        if not cur_targets:
            cur_targets = [idx]
            cur_lo, cur_hi = lo, hi
        elif lo <= cur_hi + 1 and len(cur_targets) < max_targets_per_batch:
            cur_targets.append(idx)
            cur_hi = max(cur_hi, hi)
        else:
            _flush()
            cur_targets = [idx]
            cur_lo, cur_hi = lo, hi
    _flush()
    return batches


def estimate_reconciliation_budget(
    blocks: Sequence[Dict[str, Any]],
    *,
    target_bands: Sequence[str] = ("red",),
    only_attribution_issues: bool = False,
) -> Dict[str, Any]:
    """Compute exact target counts, batch counts, and token estimates BEFORE making any API call."""
    batches = build_escalation_windows(
        blocks, target_bands=target_bands, only_attribution_issues=only_attribution_issues
    )
    return {
        "total_blocks": len(blocks),
        "target_blocks": sum(len(b.target_indices) for b in batches),
        "num_batches": len(batches),
        "est_input_tokens": sum(b.est_input_tokens for b in batches),
        "est_output_tokens": sum(b.est_output_tokens for b in batches),
        "target_bands": list(target_bands),
    }


def build_reconciliation_prompt(
    blocks: Sequence[Dict[str, Any]],
    batch: EscalationBatch,
    characters: Sequence[Dict[str, Any]],
    *,
    max_roster_entries: int = 40,
) -> str:
    """Build a compact, deterministic literary reconciliation prompt prioritizing active scene speakers."""
    active_spks = {
        _slugify(str(blocks[idx].get("speaker_id") or ""))
        for idx in batch.window_indices
        if blocks[idx].get("speaker_id")
    }
    window_text_low = " ".join(str(blocks[idx].get("text") or "").lower() for idx in batch.window_indices)

    def _is_active(ch: Dict[str, Any]) -> bool:
        cid = _slugify(str(ch.get("id") or ""))
        if cid in active_spks:
            return True
        cname = str(ch.get("canonical_name") or "").strip().lower()
        if cname and len(cname) >= 3 and cname in window_text_low:
            return True
        return any(len(str(a)) >= 3 and str(a).lower() in window_text_low for a in (ch.get("aliases") or []))

    prioritized = [c for c in characters if _is_active(c)] + [c for c in characters if not _is_active(c)]
    roster_lines = ["  - narrator : Narrateur (narration / incises uniquement)"]
    for ch in prioritized[:max_roster_entries]:
        al = f" (alias: {', '.join(ch['aliases'][:5])})" if ch.get("aliases") else ""
        role = f" — {ch['role_summary']}" if ch.get("role_summary") else ""
        roster_lines.append(f"  - {ch['id']} : {ch['canonical_name']} [{ch.get('gender', '?')}]{al}{role}")

    target_set = set(batch.target_indices)
    scene_lines: List[str] = []
    for idx in batch.window_indices:
        b = blocks[idx]
        role_tag = "TARGET" if idx in target_set else "CTX"
        t = b.get("tags") or {}
        en_part = f" | EN=\"{b['en_text']}\"" if b.get("en_text") else ""
        rsn = "; ".join(b.get("confidence_reasons") or [])
        rsn_part = f" | flags=[{rsn}]" if (role_tag == "TARGET" and rsn) else ""
        scene_lines.append(
            f"[{role_tag}] id={b['block_id']} kind={b.get('segment_kind','narration')} "
            f"speaker={b.get('speaker_id','narrator')} emo={t.get('emotion','neutral')} "
            f"mode={t.get('vocal_mode','normal')} | FR=\"{b.get('text','')}\"{en_part}{rsn_part}"
        )

    return (
        "You are an expert French literary audiobook director reconciling and directing ONLY [TARGET] blocks.\n"
        "Use the surrounding [CTX] blocks and the CastBible roster to verify speaker identity AND direct authentic acting subtext:\n"
        "1. `speaker_id`: canonical character id from the roster (never 'narrator' on spoken dialogue; use 'narrator' for narration/attribution).\n"
        "2. `segment_kind`: one of narration, dialogue, attribution, internal_monologue.\n"
        "3. `emotion`: one of neutral, anger, fear, sad, tense, ironic, warm.\n"
        "   ACTING SUBTEXT RULE — Do NOT lazily leave spoken dialogue as `neutral` when the line carries attitude or intention!\n"
        "   - `anger`: annoyance, impatience, blunt orders, reproaches, irritated pushback (even without '!').\n"
        "   - `ironic`: sarcasm, dry wit, mockery, cynical comebacks, smug teasing.\n"
        "   - `tense`: urgent pitch, probing questions, scheming, confrontation, danger.\n"
        "   - `warm`: amused banter, bragging, playful teasing, camaraderie.\n"
        "   - `sad`: weariness, resignation, dark or haunted memories.\n"
        "   - `fear`: dread, unease, shock.\n"
        "   - `neutral`: calm descriptive narration, attribution incises, or genuinely flat factual statements ONLY.\n"
        "4. `vocal_mode`: one of normal, shout, whisper, gravel, tremor, breathy "
        "(Glokta Rule: internal_monologue MUST NOT use shout or gravel).\n"
        "5. `energy_delta`: numeric vocal energy offset in [-0.6, 0.8] (0.0 for calm narration/neutral; +0.3 to +0.8 for forceful/impatient/energetic dialogue; -0.6 to -0.2 for dry/weary/hushed dialogue).\n"
        "6. `pace_delta`: numeric tempo multiplier in [0.90, 1.10] (1.0 for normal; 1.04-1.10 for brisk/impatient/urgent lines; 0.90-0.96 for heavy/weary/deliberate lines).\n"
        "7. `llm_confidence`: honest probability in [0.0, 1.0] (use < 0.70 if truly ambiguous even with context).\n"
        "8. `rationale_fr`: concise 1-sentence justification in French.\n\n"
        "CastBible Roster:\n"
        + "\n".join(roster_lines)
        + "\n\nScene Window:\n"
        + "\n".join(scene_lines)
        + "\n\nReturn strictly a JSON object: {\"decisions\": [{\"block_id\": ..., \"speaker_id\": ..., "
        "\"segment_kind\": ..., \"emotion\": ..., \"vocal_mode\": ..., \"energy_delta\": 0.0, \"pace_delta\": 1.0, "
        "\"llm_confidence\": 0.0-1.0, \"rationale_fr\": ...}]} containing ONE entry per [TARGET] block."
    )


@dataclass
class ReconcileDecision:
    block_id: str
    speaker_id: str
    segment_kind: str
    emotion: str
    vocal_mode: str
    llm_confidence: float
    rationale_fr: str
    energy_delta: float = 0.0
    pace_delta: float = 1.0


@dataclass
class ReconcileResponse:
    decisions: List[ReconcileDecision]
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMReconcileClient(Protocol):
    """Pluggable provider interface for targeted low-confidence reconciliation."""

    provider_name: str
    model_name: str

    def reconcile_batch(
        self,
        prompt: str,
        target_block_ids: Sequence[str],
    ) -> ReconcileResponse: ...


def _read_env_or_dotenv(name: str, env_file: Optional[Path] = None) -> str:
    v = os.environ.get(name, "").strip()
    if v:
        return v
    cand = env_file or (Path.cwd() / ".env.local")
    if cand.is_file():
        for ln in cand.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s and not s.startswith("#") and "=" in s:
                k, val = s.split("=", 1)
                if k.strip() == name:
                    return val.strip().strip('"').strip("'")
    return ""


def _parse_decisions_json(raw_text: str) -> List[ReconcileDecision]:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    obj = json.loads(txt)
    items = obj.get("decisions") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    out: List[ReconcileDecision] = []
    for it in items:
        if not isinstance(it, dict) or not it.get("block_id"):
            continue
        try:
            lc = float(it.get("llm_confidence", 0.75))
            if not math.isfinite(lc):
                lc = 0.75
        except (TypeError, ValueError):
            lc = 0.75
        try:
            ed = float(it.get("energy_delta", 0.0))
            if not math.isfinite(ed):
                ed = 0.0
        except (TypeError, ValueError):
            ed = 0.0
        try:
            pd = float(it.get("pace_delta", 1.0))
            if not math.isfinite(pd):
                pd = 1.0
        except (TypeError, ValueError):
            pd = 1.0
        out.append(
            ReconcileDecision(
                block_id=str(it["block_id"]).strip(),
                speaker_id=str(it.get("speaker_id") or "narrator").strip(),
                segment_kind=str(it.get("segment_kind") or "narration").strip().lower(),
                emotion=str(it.get("emotion") or "neutral").strip().lower(),
                vocal_mode=str(it.get("vocal_mode") or "normal").strip().lower(),
                llm_confidence=max(0.0, min(1.0, lc)),
                rationale_fr=str(it.get("rationale_fr") or "").strip()[:240],
                energy_delta=max(-0.8, min(0.9, ed)),
                pace_delta=max(0.86, min(1.12, pd)),
            )
        )
    return out


class GeminiReconcileClient:
    """Zero-dependency Gemini REST client using `x-goog-api-key` header and Structured JSON output."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
        env_file: Optional[Path] = None,
        timeout_s: int = 90,
    ) -> None:
        self.api_key = (api_key or _read_env_or_dotenv("GEMINI_API_KEY", env_file=env_file)).strip()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is missing from environment and .env.local")
        clean_model = str(model).strip()
        if not _SAFE_GEMINI_MODEL_RE.fullmatch(clean_model):
            raise ValueError(f"Invalid Gemini model name: {clean_model!r}")
        self.provider_name = "gemini"
        self.model_name = clean_model
        self.timeout_s = timeout_s

    def reconcile_batch(self, prompt: str, target_block_ids: Sequence[str]) -> ReconcileResponse:
        # API key passed strictly via HTTP header (never in URL query string!)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        schema = {
            "type": "OBJECT",
            "properties": {
                "decisions": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "block_id": {"type": "STRING"},
                            "speaker_id": {"type": "STRING"},
                            "segment_kind": {"type": "STRING", "enum": list(SEGMENT_KINDS)},
                            "emotion": {"type": "STRING", "enum": list(EMOTION_AXES)},
                            "vocal_mode": {"type": "STRING", "enum": list(VOCAL_MODE_AXES)},
                            "energy_delta": {"type": "NUMBER"},
                            "pace_delta": {"type": "NUMBER"},
                            "llm_confidence": {"type": "NUMBER"},
                            "rationale_fr": {"type": "STRING"},
                        },
                        "required": [
                            "block_id",
                            "speaker_id",
                            "segment_kind",
                            "emotion",
                            "vocal_mode",
                            "llm_confidence",
                            "rationale_fr",
                        ],
                    },
                }
            },
            "required": ["decisions"],
        }
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = _scrub_secret(f"Gemini API HTTP {exc.code}: {exc.reason}", self.api_key)
            raise RuntimeError(detail) from None
        except Exception as exc:
            raise RuntimeError(_scrub_secret(f"Gemini API request failed: {exc}", self.api_key)) from None

        cands = body.get("candidates") or []
        if not cands:
            block_reason = (body.get("promptFeedback") or {}).get("blockReason") or "no_candidates"
            raise RuntimeError(f"Gemini returned empty candidates (blockReason={block_reason})")

        cand0 = cands[0] if isinstance(cands[0], dict) else {}
        parts = ((cand0.get("content") or {}).get("parts")) or []
        # Skip thinking/thought parts and concatenate all non-thought JSON text parts cleanly
        text = "".join(
            str(p.get("text") or "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ).strip()
        if not text:
            finish = cand0.get("finishReason") or "EMPTY_TEXT"
            raise RuntimeError(f"Gemini returned empty response text (finishReason={finish})")

        usage = body.get("usageMetadata") or {}
        return ReconcileResponse(
            decisions=_parse_decisions_json(text),
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
        )


class OpenAICompatReconcileClient:
    """OpenAI-compatible client (local Ollama / vLLM / LM Studio or cloud OpenAI)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:14b",
        api_key: Optional[str] = None,
        timeout_s: int = 120,
    ) -> None:
        clean_model = str(model).strip()
        if not _SAFE_MODEL_RE.fullmatch(clean_model):
            raise ValueError(f"Invalid model name: {clean_model!r}")
        self.base_url = base_url.rstrip("/")
        self.provider_name = "openai_compat"
        self.model_name = clean_model
        self.api_key = (api_key or os.environ.get("OPENAI_API_KEY", "") or "local-no-key").strip()
        self.timeout_s = timeout_s

    def reconcile_batch(self, prompt: str, target_block_ids: Sequence[str]) -> ReconcileResponse:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Respond strictly with valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(_scrub_secret(f"OpenAI-compatible HTTP {exc.code}: {exc.reason}", self.api_key)) from None
        except Exception as exc:
            raise RuntimeError(_scrub_secret(f"OpenAI-compatible request failed: {exc}", self.api_key)) from None

        text = str((((body.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
        if not text:
            raise RuntimeError("OpenAI-compatible endpoint returned empty message content")
        usage = body.get("usage") or {}
        return ReconcileResponse(
            decisions=_parse_decisions_json(text),
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )


class MockReconcileClient:
    """Deterministic offline reconciliation client for CPU unit & HTTP integration tests."""

    def __init__(self, canned: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.provider_name = "mock_llm"
        self.model_name = "mock-reconciler-v1"
        self.canned = canned or {}
        self.calls: int = 0

    def reconcile_batch(self, prompt: str, target_block_ids: Sequence[str]) -> ReconcileResponse:
        self.calls += 1
        decisions: List[ReconcileDecision] = []
        for bid in target_block_ids:
            cfg = self.canned.get(bid) or {}
            decisions.append(
                ReconcileDecision(
                    block_id=bid,
                    speaker_id=str(cfg.get("speaker_id", "unknown")),
                    segment_kind=str(cfg.get("segment_kind", "dialogue")),
                    emotion=str(cfg.get("emotion", "tense")),
                    vocal_mode=str(cfg.get("vocal_mode", "normal")),
                    llm_confidence=float(cfg.get("llm_confidence", 0.88)),
                    rationale_fr=str(cfg.get("rationale_fr", "Vérifié par contexte de scène et CastBible.")),
                )
            )
        return ReconcileResponse(
            decisions=decisions,
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=len(prompt) // 4,
            output_tokens=len(decisions) * 35,
        )


def resolve_default_reconcile_client(env_file: Optional[Path] = None) -> LLMReconcileClient:
    """Auto-select configured reconciliation provider (`LISEOR_LLM_BASE_URL` local first, else Gemini)."""
    local_url = _read_env_or_dotenv("LISEOR_LLM_BASE_URL", env_file=env_file)
    if local_url:
        local_model = _read_env_or_dotenv("LISEOR_LLM_MODEL", env_file=env_file) or "qwen2.5:14b"
        local_key = (
            _read_env_or_dotenv("LISEOR_LLM_API_KEY", env_file=env_file)
            or _read_env_or_dotenv("OPENAI_API_KEY", env_file=env_file)
            or None
        )
        return OpenAICompatReconcileClient(base_url=local_url, model=local_model, api_key=local_key)
    gkey = _read_env_or_dotenv("GEMINI_API_KEY", env_file=env_file)
    if gkey:
        gmodel = _read_env_or_dotenv("LISEOR_GEMINI_MODEL", env_file=env_file) or "gemini-3.5-flash-lite"
        return GeminiReconcileClient(api_key=gkey, model=gmodel)
    raise ValueError("No LLM reconciliation provider configured (set LISEOR_LLM_BASE_URL or GEMINI_API_KEY).")


def _band_from_conf(score: float) -> str:
    return "green" if score >= 0.75 else ("orange" if score >= 0.55 else "red")


def reconcile_studio_blocks(
    blocks: List[Dict[str, Any]],
    characters: Sequence[Dict[str, Any]],
    client: LLMReconcileClient,
    *,
    target_bands: Sequence[str] = ("red",),
    only_attribution_issues: bool = False,
    include_all_dialogues: bool = False,
    context_radius: int = 3,
    max_targets_per_batch: int = 30,
) -> Dict[str, Any]:
    """Run targeted LLM reconciliation in-place on low-confidence (or dialogue) non-reviewed Studio blocks."""
    batches = build_escalation_windows(
        blocks,
        target_bands=target_bands,
        only_attribution_issues=only_attribution_issues,
        include_all_dialogues=include_all_dialogues,
        context_radius=context_radius,
        max_targets_per_batch=max_targets_per_batch,
    )
    if not batches:
        return {
            "provider": client.provider_name,
            "model": client.model_name,
            "batches_run": 0,
            "reconciled_blocks": 0,
            "reconciled_block_ids": [],
            "speakers_changed": 0,
            "emotions_changed": 0,
            "modes_changed": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    norm_chars = normalize_cast_bible_characters({"characters": list(characters)})
    has_roster = len(norm_chars) > 0
    alias_lut = build_alias_lookup(norm_chars)
    by_id = {str(b["block_id"]): b for b in blocks}
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    reconciled_ids: List[str] = []
    speakers_changed = 0
    emotions_changed = 0
    modes_changed = 0
    tot_in_tok = 0
    tot_out_tok = 0

    for batch in batches:
        prompt = build_reconciliation_prompt(blocks, batch, norm_chars)
        resp = client.reconcile_batch(prompt, batch.target_block_ids)
        tot_in_tok += int(resp.input_tokens)
        tot_out_tok += int(resp.output_tokens)
        allowed_ids = set(batch.target_block_ids)

        for dec in resp.decisions:
            # Deduplicate: each target block is applied at most once per batch!
            if dec.block_id not in allowed_ids:
                continue
            allowed_ids.discard(dec.block_id)

            blk = by_id.get(dec.block_id)
            if blk is None or blk.get("reviewed"):
                continue

            old_spk = str(blk.get("speaker_id") or "narrator").strip().lower()
            old_kind = str(blk.get("segment_kind") or "narration").strip().lower()
            tags = dict(blk.get("tags") or {})
            old_emo = str(tags.get("emotion") or "neutral").strip().lower()
            old_mode = str(tags.get("vocal_mode") or "normal").strip().lower()

            new_kind = dec.segment_kind if dec.segment_kind in _VALID_SEG else old_kind
            raw_spk_key = dec.speaker_id.strip().lower()
            raw_slug = _slugify(raw_spk_key)
            phantom_rejected = False
            if new_kind in ("narration", "attribution"):
                new_spk = "narrator"
            else:
                resolved = alias_lut.get(raw_spk_key) or (alias_lut.get(raw_slug) if raw_slug else None)
                if resolved is not None:
                    new_spk = resolved
                elif (not has_roster) and raw_slug and raw_slug != "none":
                    new_spk = raw_slug
                else:
                    # Roster exists and LLM invented an unlisted character -> keep old speaker and keep flagged!
                    new_spk = old_spk
                    phantom_rejected = True

            new_emo = dec.emotion if dec.emotion in _VALID_EMO else old_emo
            new_mode = dec.vocal_mode if dec.vocal_mode in _VALID_MODE else old_mode
            # Strict Glokta Rule: internal_monologue never uses shout/gravel
            if new_kind == "internal_monologue" and new_mode in ("shout", "gravel"):
                new_mode = "normal"

            if new_spk != old_spk:
                speakers_changed += 1
            if new_emo != old_emo:
                emotions_changed += 1
            if new_mode != old_mode:
                modes_changed += 1

            blk["speaker_id"] = new_spk
            blk["segment_kind"] = new_kind
            tags["emotion"] = new_emo
            try:
                cur_emo_int = float(tags.get("emotion_intensity", 0.35))
                if not math.isfinite(cur_emo_int):
                    cur_emo_int = 0.35
            except (TypeError, ValueError):
                cur_emo_int = 0.35
            if new_emo != "neutral" and cur_emo_int < 0.50:
                tags["emotion_intensity"] = 0.65
            elif new_emo == "neutral":
                tags["emotion_intensity"] = 0.25

            tags["vocal_mode"] = new_mode
            try:
                cur_mode_int = float(tags.get("vocal_mode_intensity", 0.0))
                if not math.isfinite(cur_mode_int):
                    cur_mode_int = 0.0
            except (TypeError, ValueError):
                cur_mode_int = 0.0
            if new_mode != "normal" and cur_mode_int < 0.45:
                tags["vocal_mode_intensity"] = 0.65
            elif new_mode == "normal":
                tags["vocal_mode_intensity"] = 0.0
            if new_kind == "internal_monologue":
                tags["f0_shift_st"] = 0.0
            if new_kind in ("dialogue", "internal_monologue"):
                if abs(dec.energy_delta) >= 0.10:
                    tags["energy_z"] = round(float(max(-1.0, min(1.0, dec.energy_delta))), 3)
                if abs(dec.pace_delta - 1.0) >= 0.02:
                    tags["pace_scale"] = round(float(max(0.86, min(1.12, dec.pace_delta))), 3)
            blk["tags"] = tags

            # Honest calibrated confidence using unified 0.75 / 0.55 thresholds
            lc = float(max(0.25, min(0.95, dec.llm_confidence)))
            attr_c = lc
            extra_warn: List[str] = []
            if new_kind == "dialogue" and new_spk in ("", "unknown", "narrator", "none"):
                attr_c = min(attr_c, 0.34)
                extra_warn.append("[Personnage] Dialogue toujours sans personnage valide après LLM")
            elif new_kind == "internal_monologue" and new_spk in ("", "unknown", "none"):
                attr_c = min(attr_c, 0.45)
                extra_warn.append("[Personnage] Monologue interne sans personnage après LLM")
            elif phantom_rejected:
                attr_c = min(attr_c, 0.45)
                extra_warn.append(f"[Personnage] Proposition LLM hors CastBible ignorée ({dec.speaker_id})")

            raw_prev_pros = blk.get("prosody_confidence")
            try:
                prev_pros = float(raw_prev_pros) if raw_prev_pros is not None else lc
                if not math.isfinite(prev_pros):
                    prev_pros = lc
            except (TypeError, ValueError):
                prev_pros = lc
            pros_c = round(max(prev_pros, lc), 4)
            attr_c = round(attr_c, 4)
            glob_c = round(min(attr_c, pros_c), 4)

            blk["attribution_confidence"] = attr_c
            blk["attribution_band"] = _band_from_conf(attr_c)
            blk["prosody_confidence"] = pros_c
            blk["prosody_band"] = _band_from_conf(pros_c)
            blk["confidence"] = glob_c
            blk["confidence_pct"] = int(round(glob_c * 100.0))
            blk["confidence_band"] = _band_from_conf(glob_c)

            rationale = dec.rationale_fr or "Réconcilié avec le contexte de scène et la CastBible."
            blk["confidence_reasons"] = extra_warn + [f"[LLM réconcilié · {resp.model}] {rationale}"]
            blk["provenance"] = "llm_reconciled"
            blk["llm_audit"] = {
                "timestamp": now_iso,
                "provider": resp.provider,
                "model": resp.model,
                "llm_confidence": round(lc, 4),
                "rationale_fr": rationale,
                "before": {"speaker_id": old_spk, "segment_kind": old_kind, "emotion": old_emo, "vocal_mode": old_mode},
                "after": {"speaker_id": new_spk, "segment_kind": new_kind, "emotion": new_emo, "vocal_mode": new_mode},
            }
            reconciled_ids.append(dec.block_id)

    return {
        "provider": client.provider_name,
        "model": client.model_name,
        "batches_run": len(batches),
        "reconciled_blocks": len(reconciled_ids),
        "reconciled_block_ids": reconciled_ids,
        "speakers_changed": speakers_changed,
        "emotions_changed": emotions_changed,
        "modes_changed": modes_changed,
        "input_tokens": tot_in_tok,
        "output_tokens": tot_out_tok,
    }
