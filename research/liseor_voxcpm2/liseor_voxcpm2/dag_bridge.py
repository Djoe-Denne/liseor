"""Deterministic Mono-Reader Compiler from Rust `ChapterDag` + `CastBible` -> VoxCPM2 turns.

Replaces ad-hoc DAG stubs and Qwen3-TTS's 240-char greedy block merger with a clean,
zero-GPU compiler tailored for **Mono-Lecteur Théâtral Pur Continu**:
- Reads canonical Rust `DeliveryNode` fields (`fr_text`, `segment_kind`, `speaker_id`,
  `addressee_id`, `speech_verb`, `directive`, `arbitration`, `rhetorical_stance`,
  `word_emphases`, `prosody`, `pause_before_ms`, `pause_after_ms`) plus `scenes` & `edges`.
- Maps `BookCastBible` (`characters`, `vocal_sheets`, `arc_modifiers`) into expressive
  French single-narrator character incarnation cues on `Dialogue`, while enforcing the
  **Glokta Rule** (neutral/feutrée delivery on `InternalMonologue` unless explicitly enabled).
- Preserves **Narrator Emotional Contamination** on adjacent narration/attributions.
- Preserves internal pauses and intra-reply clause tempo shifts by splitting multi-sentence /
  multi-clause turns cleanly without ever merging nodes into flat 240-char blobs.
- Applies exact `PronunciationGlossary` (Python port of Rust `normalize_fr.rs`) followed by
  conservative, generic French proper-noun grapheme-phoneme respelling (e.g. preventing
  foreign Germanic/English `G+e/i` from being read as French `[ʒ]` instead of `[g]`),
  logging every rewrite while keeping zero copyrighted proper nouns in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .derived_anchors import select_anchor_key_for_turn
from .synthesis_port import build_english_acting_prompt, build_vivid_french_acting_prompt
from .tag_grammar import (
    SceneTurnSpec,
    compile_turn_instruction,
    sanitize_spoken_text,
)

# Built-in native French common words / given names starting with or containing soft `ge/gi`
# or French digraphs that must NEVER be touched by foreign proper-noun respelling.
_NATIVE_FRENCH_SOFT_G_WORDS: frozenset[str] = frozenset(
    {
        "georges", "gérard", "gérald", "géraldine", "germain", "germaine", "geneviève",
        "gilles", "gilbert", "gisèle", "ginette", "geoffroy", "géoffroy", "gédéon",
        "genève", "gênes", "gironde", "géorgie", "géorgien", "germanique", "germanie",
        "général", "générale", "généraux", "gendarme", "gendarmerie", "génie", "gens",
        "gentil", "gentille", "gentilhomme", "geste", "géant", "géante", "gel", "gelée",
        "gémir", "génération", "généreux", "génial", "genou", "genoux", "genre",
        "géographie", "géologie", "géométrie", "gérant", "gerbe", "germe", "gésir",
        "gibet", "gibier", "gifle", "gigantesque", "gilet", "girafe", "girouette", "gîte",
        "auberge", "aubergiste", "ange", "archange", "argent", "argile", "barge", "berge",
        "berger", "bourgeois", "cage", "cierge", "clergé", "collège", "congé", "cortège",
        "courage", "danger", "déluge", "éloge", "énergie", "engager", "engin", "étranger",
        "évangile", "forge", "forgeron", "fragile", "fougère", "fromage", "gage", "garage",
        "gorge", "grange", "horloge", "image", "juge", "lange", "large", "légende", "léger",
        "légion", "linge", "loge", "magie", "magicien", "manger", "marge", "ménage", "message",
        "mirage", "nage", "neige", "nuage", "orage", "orange", "orgie", "origine", "otage",
        "outrage", "ouvrage", "page", "passage", "paysage", "piège", "plage", "plonger",
        "potage", "privilège", "prodige", "protéger", "rage", "ranger", "ravage", "refuge",
        "régent", "régime", "région", "registre", "règle", "religieux", "religion", "rivage",
        "rouge", "sage", "sauvage", "sergent", "siège", "singe", "songe", "stage", "stratège",
        "stratégie", "suffrage", "tige", "tragedie", "tragédie", "tragique", "urgence", "usage",
        "vengeance", "venger", "verge", "verger", "vertige", "vestige", "vierge", "village",
        "visage", "voyage",
    }
)

# Standard French abbreviations that must not trigger intra-reply sentence splitting.
_FR_ABBREV_END_RE = re.compile(
    r"(?:\b(?:M|Mr|Mme|Mlle|Dr|Pr|St|Ste|Sr|Jr|Ch|Chap|Vol|No|Art|Fig|etc|cf|vs|av|ap)\.)\s*$",
    flags=re.IGNORECASE,
)

# French suffixes where `ge`/`gi` is inherently soft `[ʒ]` (not Germanic hard `[g]`).
_FRENCH_SOFT_G_SUFFIXES: Tuple[str, ...] = (
    "age", "ages", "ège", "èges", "ige", "iges", "oge", "oges", "uge", "uges",
    "ange", "anges", "erge", "erges", "orge", "orges", "urge", "urges",
    "logie", "logies", "gion", "gions", "gine", "gines", "gique", "giques",
    "gent", "gents", "gente", "gentes", "ger", "gers", "gère", "gères",
)

_CAPITALIZED_WORD_RE = re.compile(r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿœŒæÆ'’-]{2,})\b")


@dataclass(frozen=True)
class MonoReaderCompileOptions:
    """Configuration for compiling a Rust `ChapterDag` into continuous mono-reader turns."""

    chapter_index: int = 1
    apply_generic_fr_proper_noun_rules: bool = True
    max_clause_chars: int = 180
    min_subturn_words: int = 2
    min_subturn_chars: int = 10
    default_perspective: str = "close_third"
    seed: int = 42


@dataclass
class CompiledScenePlan:
    """Result of compiling a `ChapterDag` slice into VoxCPM2 continuous mono-reader turns."""

    turns: List[SceneTurnSpec]
    perspective: str
    pronunciation_rewrites: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


class PronunciationGlossary:
    """Exact Python port of Rust `audiobook_dag::normalize_fr::PronunciationGlossary`.

    Supports both flat `{"Xylar": "Ksilare"}` and wrapped `{"entries": {...}}` JSON,
    ignores `_`-prefixed comment keys, strips UTF-8 BOM, matches longest-key-first on
    Unicode alphabetic word boundaries, and preserves capitalization cleanly.
    """

    def __init__(self, entries: Sequence[Tuple[str, str]]) -> None:
        cleaned = [
            (str(k).strip(), str(v).strip())
            for k, v in entries
            if str(k).strip() and not str(k).strip().startswith("_") and str(v).strip()
        ]
        cleaned.sort(key=lambda kv: (-len(kv[0]), kv[0]))
        self._entries: List[Tuple[str, str, str]] = [(k, k.lower(), v) for k, v in cleaned]

    @classmethod
    def from_map(cls, mapping: Dict[str, str]) -> "PronunciationGlossary":
        return cls(list(mapping.items()))

    @classmethod
    def from_json_str(cls, raw: str) -> "PronunciationGlossary":
        cleaned = raw.lstrip("\ufeff")
        doc = json.loads(cleaned)
        if not isinstance(doc, dict):
            raise ValueError("PronunciationGlossary JSON must be an object.")
        if "entries" in doc and isinstance(doc["entries"], dict):
            mapping = doc["entries"]
        else:
            mapping = doc
        return cls.from_map({str(k): str(v) for k, v in mapping.items() if isinstance(v, str)})

    @classmethod
    def load(cls, path: Path) -> "PronunciationGlossary":
        return cls.from_json_str(Path(path).read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalpha()

    @staticmethod
    def _match_case(src: str, repl: str) -> str:
        if not src or not repl:
            return repl
        if src.isupper() and any(c.isalpha() for c in src):
            return repl.upper()
        if src[0].isupper() and not repl[0].isupper():
            return repl[0].upper() + repl[1:]
        if src.islower() and repl[0].isupper() and repl[1:].islower():
            return repl.lower()
        return repl

    def apply(self, text: str) -> Tuple[str, List[Dict[str, str]]]:
        """Apply glossary replacements in one left-to-right pass, returning `(rewritten, log)`."""
        if not self._entries or not text:
            return text, []
        n = len(text)
        low = text.lower()
        out: List[str] = []
        rewrites: List[Dict[str, str]] = []
        i = 0
        while i < n:
            matched = False
            left_ok = i == 0 or not self._is_word_char(text[i - 1])
            if left_ok:
                for _orig_k, key_low, repl in self._entries:
                    klen = len(key_low)
                    end = i + klen
                    if end <= n and low[i:end] == key_low:
                        right_ok = end == n or not self._is_word_char(text[end])
                        if right_ok:
                            src_tok = text[i:end]
                            cased = self._match_case(src_tok, repl)
                            out.append(cased)
                            if cased != src_tok:
                                rewrites.append({"orig": src_tok, "rewritten": cased, "source": "glossary"})
                            i = end
                            matched = True
                            break
            if not matched:
                out.append(text[i])
                i += 1
        return "".join(out), rewrites


def _has_foreign_orthography_hint(token: str) -> bool:
    """Detect unambiguous non-French grapheme patterns in a capitalized proper noun."""
    low = token.lower()
    if any(c in low for c in ("k", "w")):
        return True
    if any(dig in low for dig in ("sh", "kh", "zh", "cz", "sz", "gh", "ck", "ee", "oo", "th")):
        return True
    # Germanic/Anglo-Saxon proper-noun endings combined with `g + e/i` (e.g. `Gerd`, `Bergen`, `Hagen`)
    if re.search(r"g[ei]", low) and re.search(r"(?:en|er|el|rd|rn|rt|ld|nd|sk|st|lf|rk|rg|nk|ng|nn|ll|tt|ss|on|id)$", low):
        return True
    return False


def _respell_foreign_proper_noun_fr(token: str, *, is_cast_proper_noun: bool) -> str:
    """Apply conservative French grapheme-phoneme respelling to one foreign proper noun.

    Only mutates unambiguous non-French clusters (`sh -> ch`, `kh -> k`, `zh -> j`,
    `cz -> tch`, `sz -> ch`, medial `gh -> g`, foreign `oo -> ou`, foreign `ee -> i`,
    and hard Germanic/English `g + e/i -> gu + e/i` on confirmed foreign/CastBible nouns
    not in `_NATIVE_FRENCH_SOFT_G_WORDS`).
    """
    low = token.lower()
    if low in _NATIVE_FRENCH_SOFT_G_WORDS:
        return token
    if not is_cast_proper_noun and not _has_foreign_orthography_hint(token):
        return token

    res = token
    # 1. Foreign consonant clusters (preserve leading capitalization)
    cluster_rules: Tuple[Tuple[str, str], ...] = (
        (r"Sh", "Ch"),
        (r"sh", "ch"),
        (r"Kh", "K"),
        (r"kh", "k"),
        (r"Zh", "J"),
        (r"zh", "j"),
        (r"Cz", "Tch"),
        (r"cz", "tch"),
        (r"Sz", "Ch"),
        (r"sz", "ch"),
    )
    for pat, rep in cluster_rules:
        res = re.sub(pat, rep, res)

    # 2. Foreign `gh` before back vowels or consonants (`Ghoul -> Goul`, `Brigham -> Brigam`)
    res = re.sub(r"Gh([aouAOUbcdfghjklmnpqrstvwxz])", r"G\1", res)
    res = re.sub(r"gh([aouAOUbcdfghjklmnpqrstvwxz])", r"g\1", res)

    # 3. Foreign `oo` -> `ou` (skip French `zoo`, `alcool`, `coop*`)
    if not low.startswith(("zoo", "alcool", "coop")):
        res = res.replace("Oo", "Ou").replace("oo", "ou")

    # 4. Foreign `ee` -> `i` (skip French accented `-ée`, `-éer`, or `-eet`? apply to plain ASCII `ee`)
    res = res.replace("Ee", "I").replace("ee", "i")

    # 5. Foreign Germanic/English hard `g + e/i` -> `gu + e/i` (prevents French `[ʒ]` reading!)
    res_low = res.lower()
    if not res_low.endswith(_FRENCH_SOFT_G_SUFFIXES) and res_low not in _NATIVE_FRENCH_SOFT_G_WORDS:
        if is_cast_proper_noun or _has_foreign_orthography_hint(token):
            # Avoid touching already-hard `gue`/`gui` or `gn`; only convert bare `g` before `e`/`i`
            res = re.sub(r"(?<!u)G([eiéèê])", r"Gu\1", res)
            res = re.sub(r"(?<!u)g([eiéèê])", r"gu\1", res)

    return res


def apply_fr_proper_noun_respelling(
    text: str,
    *,
    cast_proper_nouns: Optional[Set[str]] = None,
    glossary: Optional[PronunciationGlossary] = None,
    apply_generic_rules: bool = True,
) -> Tuple[str, List[Dict[str, str]]]:
    """Apply `PronunciationGlossary` (priority 1) + conservative foreign proper-noun rules (priority 2)."""
    rewrites: List[Dict[str, str]] = []
    cur = text
    glossary_targets_low: Set[str] = set()
    if glossary is not None and len(glossary) > 0:
        cur, g_log = glossary.apply(cur)
        rewrites.extend(g_log)
        glossary_targets_low = {r["rewritten"].lower() for r in g_log}

    if not apply_generic_rules or not cur:
        return cur, rewrites

    cast_low = {w.lower() for w in (cast_proper_nouns or set()) if len(w) >= 3}

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok.lower() in glossary_targets_low:
            return tok
        # Skip sentence-initial ordinary French words unless explicitly listed in CastBible
        is_cast = tok.lower() in cast_low
        if match.start() == 0 and not is_cast and not _has_foreign_orthography_hint(tok):
            return tok
        new_tok = _respell_foreign_proper_noun_fr(tok, is_cast_proper_noun=is_cast)
        if new_tok != tok:
            rewrites.append({"orig": tok, "rewritten": new_tok, "source": "generic_fr_g2p"})
        return new_tok

    out = _CAPITALIZED_WORD_RE.sub(_sub, cur)
    return out, rewrites


def _collect_cast_proper_nouns(cast_bible: Optional[Dict[str, Any]]) -> Set[str]:
    names: Set[str] = set()
    if not cast_bible:
        return names
    for ch in cast_bible.get("characters") or []:
        for raw in [ch.get("canonical_name") or ""] + list(ch.get("aliases") or []):
            for tok in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]{3,}", str(raw)):
                if tok[0].isupper() and tok.lower() not in _NATIVE_FRENCH_SOFT_G_WORDS:
                    names.add(tok)
    return names


def _build_cast_lookup(
    cast_bible: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Index `characters` and `vocal_sheets` case-insensitively by `character_id`, canonical name, and aliases."""
    chars_by_key: Dict[str, Dict[str, Any]] = {}
    sheets_by_key: Dict[str, Dict[str, Any]] = {}
    if not cast_bible:
        return chars_by_key, sheets_by_key

    for vs in cast_bible.get("vocal_sheets") or []:
        cid = str(vs.get("character_id") or "").strip().lower()
        if cid:
            sheets_by_key[cid] = vs

    for ch in cast_bible.get("characters") or []:
        cid = str(ch.get("character_id") or "").strip().lower()
        keys = [cid]
        cname = str(ch.get("canonical_name") or "").strip().lower()
        if cname:
            keys.append(cname)
        for al in ch.get("aliases") or []:
            als = str(al).strip().lower()
            if als:
                keys.append(als)
        for k in keys:
            if k:
                chars_by_key[k] = ch
                if cid in sheets_by_key and k not in sheets_by_key:
                    sheets_by_key[k] = sheets_by_key[cid]
    return chars_by_key, sheets_by_key


def _resolve_character_mono_incarnation(
    speaker_id: str,
    segment_kind: str,
    chars_by_key: Dict[str, Dict[str, Any]],
    sheets_by_key: Dict[str, Dict[str, Any]],
    chapter_index: int,
) -> Dict[str, Any]:
    """Translate a character's `CastBible` + `VocalSheet` into single-narrator French coloration.

    Strictly enforces the **Glokta Rule**: physical vocal placement, grain, age creak, and
    physical speech traits apply to spoken `dialogue` ONLY (suppressed on `internal_monologue`
    unless `anatomy.apply_to_internal_monologue` is explicitly `True`).
    """
    out: Dict[str, Any] = {
        "character_cue": None,
        "f0_shift_st": 0.0,
        "pace_ratio": 1.0,
        "gravel": 0.0,
        "breathy": 0.0,
        "gender": "male",
        "is_elderly_cracked": False,
        "apply_physical_on_monologue": False,
        "fallback_emotion": None,
    }
    key = speaker_id.strip().lower()
    if not key or key in ("narrator", "unknown"):
        return out

    ch = chars_by_key.get(key)
    vs = sheets_by_key.get(key)
    if ch is None and vs is None:
        return out

    anat = (ch or {}).get("anatomy") or {}
    apply_on_mono = bool(anat.get("apply_to_internal_monologue", False))
    out["apply_physical_on_monologue"] = apply_on_mono
    allow_physical = (segment_kind == "dialogue") or (segment_kind == "internal_monologue" and apply_on_mono)
    if not allow_physical:
        return out

    # Active multi-chapter arc modifier
    active_arc = None
    for arc in reversed((ch or {}).get("arc_modifiers") or []):
        s_ch = int(arc.get("start_chapter", 1))
        e_ch = arc.get("end_chapter")
        if chapter_index >= s_ch and (e_ch is None or chapter_index <= int(e_ch)):
            active_arc = arc
            break

    placement = str((vs or {}).get("placement") or "neutral").lower()
    grain = str((vs or {}).get("grain") or "clean").lower()
    cadence = str((vs or {}).get("cadence") or "measured").lower()
    attitude = str((vs or {}).get("attitude") or "measured_neutral").lower()
    posture = str((ch or {}).get("social_posture") or "neutral").lower()
    temperament = str(
        (active_arc or {}).get("temperament_override")
        or ((ch or {}).get("temperament") or {}).get("primary")
        or "neutral"
    ).lower()
    age_band = str(anat.get("age_band") or "adult").lower()
    gender = str(anat.get("gender") or "male").lower()
    out["gender"] = "female" if gender == "female" else "male"
    phys_traits = [str(t).lower() for t in (anat.get("physical_speech_traits") or [])]

    # Map canonical Rust `VocalSheet` / `CharacterSheet` levers -> French mono-narrator coloration
    cue_adjs: List[str] = []

    if placement in ("chest_deep", "low_heavy", "deep_chest", "sub_bass"):
        cue_adjs.append("plus grave et appuyée")
        out["f0_shift_st"] = -2.2
    elif placement in ("light_soft", "high_light", "bright"):
        cue_adjs.append("plus claire et haute")
        out["f0_shift_st"] = 2.2
    elif placement in ("nasal_pinched", "pinched", "thin"):
        cue_adjs.append("plus pincée et nasillarde")
        out["f0_shift_st"] = 1.6
    elif gender == "female":
        cue_adjs.append("plus douce et claire")
        out["f0_shift_st"] = 1.5

    if (vs or {}).get("pitch_shift_override_st") is not None:
        out["f0_shift_st"] = float((vs or {})["pitch_shift_override_st"])

    if grain in ("gravelly", "raspy") or any("gravel" in t or "rasp" in t for t in phys_traits):
        cue_adjs.append("bourrue et rocailleuse")
        out["gravel"] = 0.68
    elif grain == "impaired_articulation" or any("lisp" in t or "toothless" in t or "impediment" in t for t in phys_traits):
        cue_adjs.append("râpeuse, traînante et légèrement sifflante")
        out["gravel"] = 0.64
    elif grain in ("dry_clipped", "dry"):
        cue_adjs.append("sèche et cassante")
    elif grain in ("soft_breathy", "breathy", "smoky"):
        cue_adjs.append("voilée et soufflée")
        out["breathy"] = 0.55

    if age_band == "elderly":
        out["is_elderly_cracked"] = True
        cue_adjs.append("âgée et usée")
    elif age_band == "child":
        cue_adjs.append("juvénile et vive")
        out["f0_shift_st"] = max(out["f0_shift_st"], 2.3)

    if cadence in ("unhurried", "slow_deliberate", "halting", "drawling"):
        out["pace_ratio"] = 0.85
    elif cadence in ("brisk", "rapid", "clipped", "urgent"):
        out["pace_ratio"] = 1.15

    if (vs or {}).get("pace_scale_override") is not None:
        out["pace_ratio"] = float((vs or {})["pace_scale_override"])

    if (vs or {}).get("anchor_bias"):
        out["fallback_emotion"] = str((vs or {})["anchor_bias"]).lower()

    if posture == "commanding" or attitude == "commanding":
        cue_adjs.append("autoritaire")
    elif posture == "menacing_calm":
        cue_adjs.append("calme et menaçante")
        out["fallback_emotion"] = out["fallback_emotion"] or "tense"
    elif (
        posture == "mocking"
        or attitude in ("deadpan_ironic", "sharp_biting", "sardonic", "mocking")
        or temperament in ("sly", "malicious")
    ):
        cue_adjs.append("sarcastique et mordante")
        out["fallback_emotion"] = out["fallback_emotion"] or "ironic"
    elif posture == "submissive_whiny":
        cue_adjs.append("craintive et pressée")
        out["fallback_emotion"] = out["fallback_emotion"] or "fear"
    elif posture == "deferential":
        cue_adjs.append("retenue et déférente")
    elif posture == "weary":
        cue_adjs.append("lasse et désabusée")
        out["fallback_emotion"] = out["fallback_emotion"] or "sad"
    elif attitude == "academic_precise":
        cue_adjs.append("précise et posée")
    elif attitude == "colloquial_blunt" or temperament == "biting_gruff":
        cue_adjs.append("bourrue et directe")
    elif temperament == "choleric":
        cue_adjs.append("vive et emportée")
    elif temperament == "austere" or attitude == "icy":
        cue_adjs.append("froide et hautaine")
    elif attitude == "warm_gentle" or temperament in ("affable", "jovial"):
        cue_adjs.append("chaleureuse")
        out["fallback_emotion"] = out["fallback_emotion"] or "warm"

    if cue_adjs:
        # Keep concise (top 2 traits) so prompt stays natural and strictly in-distribution
        deduped = list(dict.fromkeys(cue_adjs))[:2]
        out["character_cue"] = f"voix {', '.join(deduped)}"
    return out


def _split_node_text_into_clauses(
    text: str,
    *,
    max_clause_chars: int = 180,
    min_subturn_words: int = 2,
    min_subturn_chars: int = 10,
) -> List[Tuple[str, int]]:
    """Split one `DeliveryNode` text into `(clause_text, internal_pause_ms)` sub-turns.

    Preserves internal dramatic pauses and tempo shifts without creating tiny fragments,
    except allowing dramatic 1-word exclamations/questions (`"Non !"`, `"Attends..."`).
    """
    clean = sanitize_spoken_text(text)
    if not clean:
        return []

    def _is_valid_piece(piece: str) -> bool:
        p = piece.strip(" «»\"'—–-")
        if not p:
            return False
        words = [w for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ0-9]+", p)]
        if len(words) >= min_subturn_words and len(p) >= min_subturn_chars:
            return True
        # Allow short dramatic 1-word exclamations / questions / trailing ellipses
        if len(words) >= 1 and p[-1] in ("!", "?", "…"):
            return True
        return False

    # Pass 1: split on internal sentence-ending punctuation (`.`, `!`, `?`, `…`) protecting abbreviations
    raw_clauses: List[Tuple[str, int]] = []
    start = 0
    n = len(clean)
    i = 0
    while i < n:
        ch = clean[i]
        is_ellipsis = ch == "…" or clean[i : i + 3] == "..."
        is_sent_end = ch in ("!", "?", ".") or is_ellipsis
        if is_sent_end:
            end = i + 3 if (not ch == "…" and clean[i : i + 3] == "...") else i + 1
            # Absorb trailing closing quotes `»` or `"` attached to the punctuation
            while end < n and clean[end] in (" ", "\u00a0", "\u202f", "»", "\"", "”"):
                if clean[end] in ("»", "\"", "”"):
                    end += 1
                    break
                if end + 1 < n and clean[end + 1] in ("»", "\"", "”"):
                    end += 2
                    break
                break
            candidate = clean[start:end].strip()
            rest = clean[end:].strip()
            if rest and not (ch == "." and not is_ellipsis and _FR_ABBREV_END_RE.search(candidate)):
                if _is_valid_piece(candidate) and _is_valid_piece(rest):
                    pause_ms = 320 if is_ellipsis else (340 if ch in ("!", "?") else 260)
                    raw_clauses.append((candidate, pause_ms))
                    start = end
                    i = end
                    continue
            i = end
            continue
        i += 1
    tail = clean[start:].strip()
    if tail:
        raw_clauses.append((tail, 0))

    if not raw_clauses:
        return [(clean, 0)]

    # Pass 2: split long clauses (> max_clause_chars) on `;`, `:`, `—`, or fallback `,`
    final_clauses: List[Tuple[str, int]] = []
    for cl_idx, (cl_text, pause_after_cl) in enumerate(raw_clauses):
        in_pause = raw_clauses[cl_idx - 1][1] if cl_idx > 0 else 0
        if len(cl_text) <= max_clause_chars:
            final_clauses.append((cl_text, in_pause))
            continue

        # Find best interior split point near midpoint on strong delimiters first, then `,`
        mid = len(cl_text) // 2
        best_pos = -1
        best_dist = 10**9
        best_p_ms = 220
        for delim_pat, p_ms in ((r"[;:—–]\s+", 240), (r",\s+", 180)):
            for m in re.finditer(delim_pat, cl_text):
                pos = m.end()
                left, right = cl_text[:pos].strip(), cl_text[pos:].strip()
                if _is_valid_piece(left) and _is_valid_piece(right):
                    d = abs(pos - mid)
                    if d < best_dist:
                        best_dist = d
                        best_pos = pos
                        best_p_ms = p_ms
            if best_pos >= 0:
                break
        if best_pos >= 0:
            final_clauses.append((cl_text[:best_pos].strip(), in_pause))
            final_clauses.append((cl_text[best_pos:].strip(), best_p_ms))
        else:
            final_clauses.append((cl_text, in_pause))

    return final_clauses


def _map_directive_to_emotions_and_modes(
    node: Dict[str, Any],
    clause_text: str,
    segment_kind: str,
    fallback_emotion: Optional[str] = None,
) -> Tuple[Dict[str, float], Dict[str, float], str, Optional[float]]:
    """Map Rust `DeliveryNode` (`directive`, `arbitration`, `speech_verb`, `rhetorical_stance`, `prosody`)
    into `(emotions, vocal_modes, dynamic_level, cfg_override)`."""
    directive = node.get("directive") or {}
    arb = node.get("arbitration") or {}
    pros = node.get("prosody") or {}

    bucket = str(arb.get("resolved_emotion") or directive.get("emotion") or "neutral").lower()
    intensity = float(arb.get("resolved_intensity") or directive.get("intensity") or 0.45)
    verb = str(node.get("speech_verb") or "").lower()
    stance = str(node.get("rhetorical_stance") or "").lower()
    arousal = str(arb.get("arousal_band") or "").lower()

    if bucket == "neutral" and fallback_emotion and segment_kind == "dialogue":
        bucket = fallback_emotion
        intensity = max(intensity, 0.55)

    emo: Dict[str, float] = {}
    modes: Dict[str, float] = {}
    dyn = "normal"
    cfg_ov: Optional[float] = None

    has_excl = "!" in clause_text
    low = clause_text.lower()

    if bucket == "whisper" or any(v in verb for v in ("chuchot", "murmur", "susurr", "souffl")):
        modes["whisper"] = max(0.82, intensity)
        modes["breathy"] = 0.72
        emo["tense"] = 0.45
        dyn = "whisper"
        cfg_ov = 2.3
    elif bucket == "anger":
        emo["anger"] = max(0.55, intensity)
        if intensity >= 0.76 or arousal == "high" or any(v in verb for v in ("hurl", "aboy", "aboie", "tonn", "vocif", "cria", "crie", "braill", "gueul")):
            if has_excl or intensity >= 0.80 or arousal == "high":
                modes["shout"] = max(0.75, intensity)
                dyn = "shout"
                cfg_ov = 2.4
            else:
                dyn = "firm"
        else:
            dyn = "firm"
    elif bucket == "fear":
        emo["fear"] = max(0.60, intensity)
        modes["tremor"] = max(0.55, intensity * 0.85)
        modes["breathy"] = 0.58
        if has_excl and (intensity >= 0.78 or arousal == "high"):
            modes["shout"] = 0.65
            dyn = "shout"
            cfg_ov = 2.4
        else:
            dyn = "intense"
            cfg_ov = 2.25
    elif bucket in ("tense", "ominous"):
        emo["tense"] = max(0.55, intensity)
        dyn = "firm" if segment_kind == "dialogue" else "normal"
    elif bucket in ("ironic", "cold"):
        emo["ironic"] = max(0.55, intensity)
    elif bucket == "sad":
        emo["sad"] = max(0.58, intensity)
        dyn = "soft"
    elif bucket == "warm":
        emo["warm"] = max(0.60, intensity)

    if stance in ("ironic", "sarcastic"):
        emo["ironic"] = max(emo.get("ironic", 0.0), 0.65)
    elif stance in ("nervous", "hesitant"):
        emo["tense"] = max(emo.get("tense", 0.0), 0.55)
        modes["tremor"] = max(modes.get("tremor", 0.0), 0.45)
    elif stance == "urgent":
        emo["tense"] = max(emo.get("tense", 0.0), 0.65)
        dyn = "intense" if dyn == "normal" else dyn
    elif stance == "commanding":
        dyn = "firm" if dyn == "normal" else dyn

    if segment_kind in ("attribution", "internal_monologue"):
        dyn = "soft"
        modes.pop("shout", None)

    # Acoustic prosody fallback when source audiobook alignment is present
    if pros:
        z_rms = float(pros.get("z_rms") or 0.0)
        if z_rms <= -1.4 and dyn == "normal":
            dyn = "soft"
        elif z_rms >= 1.5 and segment_kind == "dialogue" and has_excl:
            modes["shout"] = max(modes.get("shout", 0.0), 0.72)
            dyn = "shout"
            cfg_ov = max(cfg_ov or 2.0, 2.4)

    # Lexical safety cue for explicit stage-whisper verbs inside dialogue text only
    if segment_kind == "dialogue" and any(w in low for w in ("chut", "tais-toi doucement")):
        modes["whisper"] = max(modes.get("whisper", 0.0), 0.75)
        dyn = "whisper"

    return emo, modes, dyn, cfg_ov


def _normalize_segment_kind(raw: Any) -> str:
    sk = str(raw or "narration").strip().lower()
    if "monologue" in sk:
        return "internal_monologue"
    if "attrib" in sk or "incise" in sk:
        return "attribution"
    if "dial" in sk:
        return "dialogue"
    if "free_indirect" in sk:
        return "narration"
    return "narration"


def _resolve_inter_node_pause_ms(
    prev_node: Dict[str, Any],
    cur_node: Dict[str, Any],
    edge_map: Dict[Tuple[int, int], Dict[str, Any]],
) -> int:
    """Resolve canonical inter-node pause without double-counting `pause_after` + `pause_before`."""
    prev_id = int(prev_node.get("node_id", -1))
    cur_id = int(cur_node.get("node_id", -1))
    edge = edge_map.get((prev_id, cur_id))
    if edge is not None and edge.get("pause_ms") is not None:
        base_ms = int(edge["pause_ms"])
    else:
        base_ms = max(int(prev_node.get("pause_after_ms") or 0), int(cur_node.get("pause_before_ms") or 0))

    prev_kind = _normalize_segment_kind(prev_node.get("segment_kind") or prev_node.get("kind"))
    cur_kind = _normalize_segment_kind(cur_node.get("segment_kind") or cur_node.get("kind"))
    prev_para = prev_node.get("paragraph_id")
    cur_para = cur_node.get("paragraph_id")
    prev_spk = str(prev_node.get("speaker_id") or "narrator")
    cur_spk = str(cur_node.get("speaker_id") or "narrator")
    transition = str((edge or {}).get("transition") or "").lower()

    # Apply structural floor/cap when source prosody is absent (FR-only defaults 120/280 ms)
    has_prosody = prev_node.get("prosody") is not None or cur_node.get("prosody") is not None
    if not has_prosody:
        if transition == "paragraph_break" or (prev_para is not None and cur_para is not None and prev_para != cur_para):
            base_ms = max(base_ms, 480)
        elif transition == "speaker_switch" or (prev_kind == "dialogue" and cur_kind == "dialogue" and prev_spk != cur_spk):
            base_ms = max(base_ms, 340)
        elif prev_kind == "dialogue" and cur_kind == "attribution":
            prev_txt = str(prev_node.get("fr_text") or prev_node.get("text") or "").rstrip()
            if prev_txt.endswith(("!", "?", "…")):
                base_ms = max(base_ms, 220)
        elif prev_kind == "attribution" and cur_kind == "dialogue" and cur_para == prev_para:
            base_ms = min(base_ms, 160)

    return max(0, min(2000, base_ms))


def compile_chapter_dag_to_mono_turns(
    chapter_dag: Dict[str, Any],
    *,
    cast_bible: Optional[Dict[str, Any]] = None,
    pronunciation_glossary: Optional[PronunciationGlossary | Dict[str, str]] = None,
    node_range: Optional[Tuple[int, int]] = None,
    options: MonoReaderCompileOptions = MonoReaderCompileOptions(),
) -> CompiledScenePlan:
    """Compile a Rust `ChapterDag` (or scene dict with `nodes`) into mono-reader `SceneTurnSpec`s."""
    all_nodes: List[Dict[str, Any]] = list(chapter_dag.get("nodes") or [])
    if node_range is not None:
        lo, hi = node_range
        nodes = [nd for idx, nd in enumerate(all_nodes) if lo <= int(nd.get("node_id", idx)) <= hi]
    else:
        nodes = all_nodes

    scenes = chapter_dag.get("scenes") or []
    perspective = str(
        (scenes[0].get("perspective") if scenes and isinstance(scenes[0], dict) else None)
        or chapter_dag.get("perspective")
        or options.default_perspective
    ).lower()

    edge_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for e in chapter_dag.get("edges") or []:
        if str(e.get("edge_type", "")).lower() == "next_delivery":
            edge_map[(int(e["from_node"]), int(e["to_node"]))] = e

    glossary_obj: Optional[PronunciationGlossary] = None
    if isinstance(pronunciation_glossary, PronunciationGlossary):
        glossary_obj = pronunciation_glossary
    elif isinstance(pronunciation_glossary, dict) and pronunciation_glossary:
        glossary_obj = PronunciationGlossary.from_map(pronunciation_glossary)

    chars_by_key, sheets_by_key = _build_cast_lookup(cast_bible)
    cast_proper_nouns = _collect_cast_proper_nouns(cast_bible)

    # Pre-scan dialogue emotions per node for Narrator Emotional Contamination
    node_kinds = [_normalize_segment_kind(nd.get("segment_kind") or nd.get("kind")) for nd in nodes]
    node_emos: List[str] = []
    for nd in nodes:
        arb = nd.get("arbitration") or {}
        d = nd.get("directive") or {}
        node_emos.append(str(arb.get("resolved_emotion") or d.get("emotion") or "neutral").lower())

    def _narrator_contamination_at(idx: int, kind: str) -> Optional[str]:
        if kind not in ("narration", "attribution"):
            return None
        if perspective == "omniscient_third" and kind != "attribution":
            return None
        radius = 1 if kind == "attribution" else 2
        for dist in range(1, radius + 1):
            for nb in (idx - dist, idx + dist):
                if 0 <= nb < len(nodes) and node_kinds[nb] == "dialogue":
                    e_nb = node_emos[nb]
                    if e_nb in ("fear", "tense", "ominous"):
                        return "fear"
                    if e_nb == "anger":
                        return "anger"
        return None

    turns: List[SceneTurnSpec] = []
    all_rewrites: List[Dict[str, Any]] = []
    prev_node_kept: Optional[Dict[str, Any]] = None

    for idx, nd in enumerate(nodes):
        raw_txt = str(nd.get("fr_text") if nd.get("fr_text") is not None else (nd.get("text") or "")).strip()
        if not raw_txt:
            continue
        sk = node_kinds[idx]
        spk_id = str(nd.get("speaker_id") or "narrator").strip() or "narrator"
        node_id = int(nd.get("node_id", idx))
        contam = _narrator_contamination_at(idx, sk)

        # Resolve CastBible single-narrator character vocal traits (respecting Glokta Rule!)
        char_mod = _resolve_character_mono_incarnation(
            spk_id, sk, chars_by_key, sheets_by_key, options.chapter_index
        )

        # Resolve inter-node pause before the first sub-turn of this node
        inter_node_pause_ms: Optional[int] = None
        is_para_start = False
        if prev_node_kept is not None:
            inter_node_pause_ms = _resolve_inter_node_pause_ms(prev_node_kept, nd, edge_map)
            p_prev = prev_node_kept.get("paragraph_id")
            p_cur = nd.get("paragraph_id")
            is_para_start = p_prev is not None and p_cur is not None and p_prev != p_cur
        else:
            is_para_start = True

        # Preserve intra-reply clause tempo shifts & pauses (NO 240-char greedy merging!)
        clauses = _split_node_text_into_clauses(
            raw_txt,
            max_clause_chars=options.max_clause_chars,
            min_subturn_words=options.min_subturn_words,
            min_subturn_chars=options.min_subturn_chars,
        )
        word_emphases = nd.get("word_emphases") or []

        # Pacing override from directive or prosody
        directive = nd.get("directive") or {}
        pacing_str = str(directive.get("pacing") or "normal").lower()
        base_pace = float(char_mod["pace_ratio"])
        if pacing_str in ("slow", "deliberate"):
            base_pace = min(base_pace, 0.84)
        elif pacing_str in ("fast", "urgent", "brisk"):
            base_pace = max(base_pace, 1.18)
        pros = nd.get("prosody") or {}
        if pros.get("art_rate_ratio"):
            art_r = float(pros["art_rate_ratio"])
            if 0.65 <= art_r <= 1.45:
                base_pace = 0.5 * base_pace + 0.5 * art_r

        for cl_i, (cl_display, internal_pause_ms) in enumerate(clauses):
            spoken_cl, cl_rewrites = apply_fr_proper_noun_respelling(
                cl_display,
                cast_proper_nouns=cast_proper_nouns,
                glossary=glossary_obj,
                apply_generic_rules=options.apply_generic_fr_proper_noun_rules,
            )
            turn_idx = len(turns)
            for rw in cl_rewrites:
                all_rewrites.append({"turn_index": turn_idx, "node_id": node_id, **rw})

            emo, modes, dyn, cfg_ov = _map_directive_to_emotions_and_modes(
                nd,
                spoken_cl,
                sk,
                fallback_emotion=char_mod["fallback_emotion"],
            )
            # Lookahead onto immediately following attribution verb (e.g. `grommela-t-il`, `cria-t-il`, `persifla-t-il`)
            if sk == "dialogue" and idx + 1 < len(nodes) and node_kinds[idx + 1] == "attribution":
                next_att_low = str(nodes[idx + 1].get("fr_text") or nodes[idx + 1].get("text") or "").lower()
                if any(v in next_att_low for v in ("grommel", "marmonn", "bougonn", "grogn", "râl")):
                    if dyn == "shout":
                        dyn = "firm"
                        modes.pop("shout", None)
                        cfg_ov = min(float(cfg_ov or 2.1), 2.15)
                elif any(v in next_att_low for v in ("hurl", "aboy", "aboie", "tonn", "vocif", "braill", "rugi", "s'écri", "s’écri")) or re.search(r"\bcri(?:a|e|èrent|ant)\b", next_att_low):
                    modes["shout"] = max(modes.get("shout", 0.0), 0.85)
                    dyn = "shout"
                    cfg_ov = max(float(cfg_ov or 2.0), 2.6)
                elif any(v in next_att_low for v in ("chuchot", "murmur", "souffl", "susurr")):
                    modes["whisper"] = max(modes.get("whisper", 0.0), 0.85)
                    modes["breathy"] = max(modes.get("breathy", 0.0), 0.72)
                    dyn = "whisper"
                    cfg_ov = max(float(cfg_ov or 2.0), 2.3)
                elif any(v in next_att_low for v in ("persifl", "raill", "rican", "ironis", "moqu")):
                    emo["ironic"] = max(emo.get("ironic", 0.0), 0.85)

            # Unlock theatrical lora=0.0 acting on sharp sarcasm/irony so mock/sneer is never flattened!
            if sk == "dialogue" and dyn in ("normal", "firm") and float(emo.get("ironic", 0.0)) >= 0.55:
                dyn = "theatrical"
                cfg_ov = max(float(cfg_ov or 2.0), 2.35)

            if char_mod["gravel"] > 0.0 and sk == "dialogue":
                modes["gravel"] = max(modes.get("gravel", 0.0), float(char_mod["gravel"]))
            if char_mod["breathy"] > 0.0 and sk == "dialogue":
                modes["breathy"] = max(modes.get("breathy", 0.0), float(char_mod["breathy"]))

            # Match DAG `word_emphases` onto this specific sub-turn clause
            stretched_w: Optional[str] = None
            stretch_r = 1.0
            cl_words_low = {w.lower(): w for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", spoken_cl)}
            for we in word_emphases:
                fw = str(we.get("fr_word") or "").strip()
                if not fw:
                    continue
                # Remap emphasized word through glossary/respelling if needed
                fw_mapped, _ = apply_fr_proper_noun_respelling(
                    fw,
                    cast_proper_nouns=cast_proper_nouns,
                    glossary=glossary_obj,
                    apply_generic_rules=options.apply_generic_fr_proper_noun_rules,
                )
                if fw_mapped.lower() in cl_words_low:
                    r = float(we.get("source_elongation_ratio") or 1.8)
                    if r > stretch_r:
                        stretch_r = r
                        stretched_w = cl_words_low[fw_mapped.lower()]
            if stretched_w is not None:
                cfg_ov = max(cfg_ov or 2.0, 2.25)

            # Clause-local punctuation dynamics (e.g. calm setup -> sharp `!` command!)
            cl_excl = "!" in spoken_cl
            cl_quest = "?" in spoken_cl
            cl_pace = base_pace
            if sk == "attribution" and len(spoken_cl) <= 26:
                cl_pace = max(cl_pace, 1.15)
            elif cl_excl and (dyn in ("shout", "firm", "intense")):
                cl_pace = max(cl_pace, 1.12)
            elif spoken_cl.endswith("…") or spoken_cl.endswith("..."):
                cl_pace = min(cl_pace, 0.88)

            final_slope = -1.8 if (cl_excl and emo.get("fear", 0.0) < 0.4) else (1.8 if cl_quest else 0.0)
            if pros.get("final_f0_delta_st") is not None and cl_i == len(clauses) - 1:
                final_slope = float(pros["final_f0_delta_st"])

            inst = compile_turn_instruction(
                segment_kind=sk,
                emotions=emo,
                vocal_modes=modes,
                pace_ratio=cl_pace,
                f0_shift_st=float(char_mod["f0_shift_st"]),
                rms_rel_db=5.5 if dyn == "shout" else (-6.5 if dyn == "whisper" else 0.0),
                final_f0_slope_st=final_slope,
                ends_with_excl=cl_excl,
                ends_with_question=cl_quest,
                stretched_word=stretched_w,
                stretch_ratio=stretch_r,
                narrator_contamination=contam,
                character_cue=char_mod["character_cue"],
                is_elderly_cracked=bool(char_mod["is_elderly_cracked"]),
                apply_physical_on_monologue=bool(char_mod["apply_physical_on_monologue"]),
                seed=options.seed + turn_idx * 19,
            )

            eff_pause_ms: Optional[int]
            if turn_idx == 0:
                eff_pause_ms = None
            elif cl_i == 0:
                eff_pause_ms = inter_node_pause_ms if (inter_node_pause_ms and inter_node_pause_ms >= 120) else None
            else:
                eff_pause_ms = internal_pause_ms if internal_pause_ms >= 120 else None

            inst_vivid_fr = build_vivid_french_acting_prompt(
                segment_kind=sk,
                dynamic_level=dyn,
                emotions=emo,
                vocal_modes=modes,
                gender=str(char_mod.get("gender", "male")),
                f0_shift_st=float(char_mod["f0_shift_st"]),
                gravel=float(char_mod["gravel"]),
                pace_ratio=cl_pace,
                is_elderly_cracked=bool(char_mod["is_elderly_cracked"]),
                apply_physical_on_monologue=bool(char_mod["apply_physical_on_monologue"]),
                stretched_word=stretched_w,
                narrator_contamination=contam,
            )
            inst_en = build_english_acting_prompt(
                segment_kind=sk,
                dynamic_level=dyn,
                emotions=emo,
                vocal_modes=modes,
                f0_shift_st=float(char_mod["f0_shift_st"]),
                gravel=float(char_mod["gravel"]),
                pace_ratio=cl_pace,
                is_elderly_cracked=bool(char_mod["is_elderly_cracked"]),
                apply_physical_on_monologue=bool(char_mod["apply_physical_on_monologue"]),
                stretched_word=stretched_w,
                narrator_contamination=contam,
            )
            anc_key = select_anchor_key_for_turn(
                segment_kind=sk,
                dynamic_level=dyn,
                f0_shift_st=float(char_mod["f0_shift_st"]),
                gravel=float(char_mod["gravel"]),
                apply_physical_on_monologue=bool(char_mod["apply_physical_on_monologue"]),
            )
            turns.append(
                SceneTurnSpec(
                    text=spoken_cl,
                    instruction=inst,
                    instruction_en=inst_en,
                    instruction_vivid_fr=inst_vivid_fr,
                    segment_kind=sk,
                    exact_pause_before_ms=eff_pause_ms,
                    stretched_word=stretched_w,
                    speaker_id=spk_id if sk in ("dialogue", "internal_monologue") else "narrator",
                    dynamic_level=dyn,
                    cfg_override=cfg_ov,
                    is_paragraph_start=(is_para_start and cl_i == 0),
                    display_text=cl_display if cl_display != spoken_cl else None,
                    source_node_id=node_id,
                    anchor_key=anc_key,
                )
            )
        prev_node_kept = nd

    stats = {
        "input_nodes": len(nodes),
        "compiled_turns": len(turns),
        "clause_splits": max(0, len(turns) - len(nodes)),
        "pronunciation_rewrites": len(all_rewrites),
        "turns_with_pause_clock": sum(1 for t in turns if t.exact_pause_before_ms is not None),
        "turns_with_stretched_word": sum(1 for t in turns if t.stretched_word is not None),
    }
    return CompiledScenePlan(
        turns=turns,
        perspective=perspective,
        pronunciation_rewrites=all_rewrites,
        stats=stats,
    )
