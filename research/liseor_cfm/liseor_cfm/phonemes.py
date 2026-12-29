"""French IPA phoneme vocabulary, pluggable G2P (espeak-ng + rule fallback), and lexical projection.

Track A strictly contains phonemes and explicit timing/non-verbal tokens (`<sil>`, `<breath>`,
`<sigh>`, `<gasp>`). Acting tags and emotions live exclusively in Track B via `LexicalDirector`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import EMOTION_AXES, VOCAL_MODE_AXES

# Explicit non-verbal / structural tokens carried on Track A with controllable durations.
SPECIAL_TOKENS: Tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<sil>",
    "<breath>",
    "<sigh>",
    "<gasp>",
    "<w>",   # word boundary (0-2 frames naturally; optional micro-pause anchor)
    "<cl>",  # clause boundary (comma / semicolon)
)

# Canonical French IPA inventory (vowels, nasal vowels, glides, consonants, stress/length markers).
FRENCH_IPA_PHONEMES: Tuple[str, ...] = (
    # Oral vowels
    "a", "ɑ", "e", "ɛ", "i", "o", "ɔ", "u", "y", "ø", "œ", "ə",
    # Nasal vowels
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃",
    # Glides / semi-vowels
    "j", "w", "ɥ",
    # Plosives
    "p", "b", "t", "d", "k", "ɡ",
    # Fricatives
    "f", "v", "s", "z", "ʃ", "ʒ",
    # Nasals & liquids
    "m", "n", "ɲ", "ŋ", "l", "ʁ",
    # Rare/loanword or espeak-ng auxiliary phones
    "h", "r", "x", "ɪ", "ʊ", "ʌ", "æ", "θ", "ð",
)

# Prosodic punctuation boundary tokens appended AFTER `FRENCH_IPA_PHONEMES` so all legacy
# token IDs `0..53` stay 100% invariant for backward compatibility while new models gain
# explicit declarative/comma/exclamation/question/ellipsis sentence-contour cues.
PUNCT_TOKENS: Tuple[str, ...] = (
    "<p:.>",
    "<p:,>",
    "<p:!>",
    "<p:?>",
    "<p:…>",
)
PUNCT_TOKEN_SET = frozenset(PUNCT_TOKENS)

# V2 extra tokens appended AFTER `PUNCT_TOKENS` so all legacy IDs `0..58` stay 100% invariant:
# - `ɹ` keeps English EARS rhotics strictly disjoint from French uvular `ʁ`,
# - `<laugh>` and `<sob>` complement `<breath>`, `<sigh>`, `<gasp>` for paralinguistic cues.
V2_EXTRA_TOKENS: Tuple[str, ...] = (
    "ɹ",
    "<laugh>",
    "<sob>",
)


def punct_to_token(trailing_punct: str) -> Optional[str]:
    """Map surface French punctuation string to its canonical Track A prosodic boundary token."""
    if not trailing_punct:
        return None
    if "?" in trailing_punct:
        return "<p:?>"
    if "!" in trailing_punct:
        return "<p:!>"
    if "…" in trailing_punct or "..." in trailing_punct:
        return "<p:…>"
    if "." in trailing_punct:
        return "<p:.>"
    if any(c in trailing_punct for c in ",;:"):
        return "<p:,>"
    return None


VOWEL_SET = frozenset({
    "a", "ɑ", "e", "ɛ", "i", "o", "ɔ", "u", "y", "ø", "œ", "ə",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃", "ɪ", "ʊ", "ʌ", "æ",
})


class PhonemeVocab:
    """Fixed integer mapping for Track A phoneme & timing symbols."""

    def __init__(self, symbols: Sequence[str] | None = None) -> None:
        base = list(SPECIAL_TOKENS) + list(FRENCH_IPA_PHONEMES) + list(PUNCT_TOKENS) + list(V2_EXTRA_TOKENS)
        if symbols is not None:
            for s in symbols:
                if s not in base:
                    base.append(s)
        self.id_to_sym: List[str] = base
        self.sym_to_id: Dict[str, int] = {s: i for i, s in enumerate(self.id_to_sym)}

    def __len__(self) -> int:
        return len(self.id_to_sym)

    @property
    def pad_id(self) -> int:
        return self.sym_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.sym_to_id["<unk>"]

    @property
    def sil_id(self) -> int:
        return self.sym_to_id["<sil>"]

    @property
    def breath_id(self) -> int:
        return self.sym_to_id["<breath>"]

    def encode(self, symbols: Sequence[str]) -> List[int]:
        return [self.sym_to_id.get(s, self.unk_id) for s in symbols]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [
            self.id_to_sym[i] if 0 <= i < len(self.id_to_sym) else "<unk>"
            for i in ids
        ]

    @staticmethod
    def is_vowel(symbol: str) -> bool:
        return symbol in VOWEL_SET

    @staticmethod
    def is_punct(symbol: str) -> bool:
        return symbol in PUNCT_TOKEN_SET


@dataclass(frozen=True)
class WordPhonemes:
    """Phonemized surface word preserving exact indices for surgical DAG overrides."""

    word_index: int
    surface: str
    phonemes: Tuple[str, ...]
    trailing_punct: str = ""


# High-frequency French function/irregular words for reliable fallback G2P without espeak-ng.
_FRENCH_EXCEPTIONS: Dict[str, Tuple[str, ...]] = {
    "un": ("œ̃",),
    "une": ("y", "n"),
    "le": ("l", "ə"),
    "la": ("l", "a"),
    "les": ("l", "e"),
    "des": ("d", "e"),
    "du": ("d", "y"),
    "de": ("d", "ə"),
    "et": ("e",),
    "est": ("ɛ",),
    "es": ("ɛ",),
    "sont": ("s", "ɔ̃"),
    "suis": ("s", "ɥ", "i"),
    "ai": ("e",),
    "as": ("a",),
    "a": ("a",),
    "à": ("a",),
    "au": ("o",),
    "aux": ("o",),
    "ce": ("s", "ə"),
    "cet": ("s", "ɛ", "t"),
    "cette": ("s", "ɛ", "t"),
    "ces": ("s", "e"),
    "c'est": ("s", "ɛ",),
    "dans": ("d", "ɑ̃"),
    "en": ("ɑ̃",),
    "on": ("ɔ̃",),
    "ou": ("u",),
    "où": ("u",),
    "ne": ("n", "ə"),
    "n'est": ("n", "ɛ"),
    "pas": ("p", "a"),
    "plus": ("p", "l", "y"),
    "que": ("k", "ə"),
    "qui": ("k", "i"),
    "quoi": ("k", "w", "a"),
    "je": ("ʒ", "ə"),
    "tu": ("t", "y"),
    "il": ("i", "l"),
    "elle": ("ɛ", "l"),
    "ils": ("i", "l"),
    "elles": ("ɛ", "l"),
    "nous": ("n", "u"),
    "vous": ("v", "u"),
    "monsieur": ("m", "ə", "s", "j", "ø"),
    "femme": ("f", "a", "m"),
    "temps": ("t", "ɑ̃"),
    "tout": ("t", "u"),
    "tous": ("t", "u", "s"),
    "trop": ("t", "ʁ", "o"),
    "très": ("t", "ʁ", "ɛ"),
    "avec": ("a", "v", "ɛ", "k"),
    "mais": ("m", "ɛ"),
    "pour": ("p", "u", "ʁ"),
    "sur": ("s", "y", "ʁ"),
    "sous": ("s", "u"),
    "rien": ("ʁ", "j", "ɛ̃"),
    "bien": ("b", "j", "ɛ̃"),
    "vaste": ("v", "a", "s", "t"),
    "vu": ("v", "y"),
    "voix": ("v", "w", "a"),
    "nuit": ("n", "ɥ", "i"),
    "pluie": ("p", "l", "ɥ", "i"),
    "peur": ("p", "œ", "ʁ"),
    "œil": ("œ", "j"),
    "yeux": ("j", "ø"),
    "chut": ("ʃ", "y", "t"),
}

# Known espeak-ng French pronunciation fixes (applied automatically when language=='fr').
_FRENCH_ESPEAK_FIXES: Dict[str, Tuple[str, ...]] = {
    "chut": ("ʃ", "y", "t"),
}

# Obligatory French liaison triggers (determiners/pronouns/short prepositions before vowel/mute-h).
_LIAISON_TRIGGERS: Dict[str, str] = {
    "les": "z",
    "des": "z",
    "ces": "z",
    "mes": "z",
    "tes": "z",
    "ses": "z",
    "nos": "z",
    "vos": "z",
    "leurs": "z",
    "aux": "z",
    "nous": "z",
    "vous": "z",
    "ils": "z",
    "elles": "z",
    "deux": "z",
    "trois": "z",
    "six": "z",
    "dix": "z",
    "très": "z",
    "plus": "z",
    "dans": "z",
    "sans": "z",
    "sous": "z",
    "un": "n",
    "mon": "n",
    "ton": "n",
    "son": "n",
    "en": "n",
    "on": "n",
    "aucun": "n",
    "tout": "t",
    "petit": "t",
    "grand": "t",
    "quand": "t",
    "est": "t",
    "c'est": "t",
}

_VOWEL_START_CHARS = frozenset("aeiouyàâäéèêëîïôöùûüœæ")
_ASPIRATED_H_STEMS = frozenset({
    "haut", "haute", "hauts", "hauteur", "haine", "hurl", "halet", "hache", "hach",
    "honte", "honteux", "héro", "héros", "hasard", "hâte", "hibou", "hériss",
    "hiss", "heurt", "hâl", "hardi", "harnach", "harpon", "hausse", "hors",
    "houle", "hublot", "huer", "huit", "hupp", "hutte", "héron", "hêtre",
    "hiérarch", "homard", "hoquet", "horde", "houblon", "hurl", "hanche", "hangar",
})

_FORBIDDEN_LIAISON_TARGETS = frozenset({"et", "onze", "onzième", "oui", "ouate", "uhlan"})
# Nasal pronouns where French forbids liaison before a vowel (preventing phantom `[n]` glide).
_NASAL_HIATUS_WORDS = frozenset({"quelqu'un", "chacun"})

# Captures French typography where `! ? ; :` are preceded by an ASCII space, NBSP (\u00a0),
# or narrow NBSP (\u202f), as well as closing guillemets/quotes between the word and punctuation.
_WORD_PUNCT_RE = re.compile(
    r"([A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+)*)"
    r"((?:[ \t\u00a0\u202f»”\"]*[,.;:?!…]+)*)"
)

# Order-sensitive IPA tokenization helper for parsing espeak-ng output (FR + EN EARS).
_IPA_COMBINING_RE = re.compile(r"(ɑ̃|ɛ̃|ɔ̃|œ̃|[aɑeɛioɔuyøœəjwɥpbtdkɡfvszʃʒmnɲŋlʁɹhrxɪʊʌæθð])")
# Inline language-switch markers emitted by espeak-ng (e.g. `(en)bʁam(fr)`) that MUST be
# stripped before IPA tokenization so `en` / `fr` are never pronounced as phonemes!
_ESPEAK_LANG_TAG_RE = re.compile(r"\([a-z]{2,3}(?:-[a-z0-9]+)?\)", flags=re.IGNORECASE)


def _fr_int_to_words(n: int) -> str:
    """Convert non-negative integer (0..9999) into natural spoken French words."""
    units = [
        "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
        "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf",
    ]
    tens = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante"]
    if n < 20:
        return units[n]
    if n < 70:
        q, r = divmod(n, 10)
        if r == 0:
            return tens[q]
        if r == 1:
            return f"{tens[q]} et un"
        return f"{tens[q]}-{units[r]}"
    if n < 80:
        r = n - 60
        return "soixante et onze" if r == 11 else f"soixante-{units[r]}"
    if n < 100:
        r = n - 80
        return "quatre-vingts" if r == 0 else f"quatre-vingt-{units[r]}"
    if n < 1000:
        q, r = divmod(n, 100)
        head = "cent" if q == 1 else f"{units[q]} cents" if r == 0 else f"{units[q]} cent"
        return head if r == 0 else f"{head} {_fr_int_to_words(r)}"
    if n < 10000:
        q, r = divmod(n, 1000)
        head = "mille" if q == 1 else f"{_fr_int_to_words(q)} mille"
        return head if r == 0 else f"{head} {_fr_int_to_words(r)}"
    return " ".join(units[int(ch)] for ch in str(n))


def verbalize_french_numbers(text: str) -> str:
    """Expand Arabic numerals in French text so digits are pronounced instead of silently dropped."""
    def _repl(m: re.Match[str]) -> str:
        return _fr_int_to_words(int(m.group(0)))

    return re.sub(r"\b\d{1,4}\b", _repl, text)


def _normalize_espeak_ipa(ipa_str: str, language: str = "fr") -> List[str]:
    """Convert raw espeak-ng IPA string into canonical `PhonemeVocab` symbols.

    Strips espeak-ng inline language-switch markers like `(en)` / `(fr)` before
    tokenization so foreign proper nouns never leak literal `e n ... f ʁ` phonemes.
    For French (`language == 'fr'`), converts rhotics to `ʁ`, projects foreign-switch
    vowels (`ɪ/ʊ/ʌ/æ/ɑ/θ/ð`) cleanly onto native French phonology, and collapses split
    `y + i` into authentic labiopalatal glide `ɥ + i`. For English (`EARS`, `language == 'en'`),
    preserves `ɹ` distinct from French `ʁ` so English acoustics never bleed into French phones.
    """
    cleaned = unicodedata.normalize("NFC", ipa_str)
    cleaned = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", cleaned)
    cleaned = _ESPEAK_LANG_TAG_RE.sub("", cleaned)
    cleaned = cleaned.replace("g", "ɡ").replace("ː", "").replace("ˈ", "").replace("ˌ", "")
    if language.startswith("fr"):
        cleaned = cleaned.replace("r", "ʁ").replace("ɹ", "ʁ")
        cleaned = cleaned.replace("ã", "ɑ̃").replace("ẽ", "ɛ̃").replace("õ", "ɔ̃")
        # Project non-French vowels/fricatives emitted by espeak foreign-word switching onto FR inventory
        cleaned = re.sub(r"ɑ(?!\u0303)", "a", cleaned)
        for src_p, dst_p in (
            ("ɪ", "i"),
            ("ʊ", "u"),
            ("ʌ", "œ"),
            ("æ", "a"),
            ("θ", "s"),
            ("ð", "z"),
            ("x", "k"),
        ):
            cleaned = cleaned.replace(src_p, dst_p)
    else:
        cleaned = cleaned.replace("ɚ", "əɹ").replace("ɝ", "əɹ").replace("ɾ", "d").replace("r", "ɹ")
    phones = _IPA_COMBINING_RE.findall(cleaned)
    if language.startswith("fr"):
        for i in range(len(phones) - 1):
            if phones[i] == "y" and phones[i + 1] == "i":
                phones[i] = "ɥ"
    return phones


def is_aspirated_h(word: str) -> bool:
    """Return True when a French word starts with an aspirated h (blocks liaison & requires hiatus)."""
    w = word.lower().lstrip("«\"'(")
    if not w.startswith("h"):
        return False
    return any(w.startswith(stem) for stem in _ASPIRATED_H_STEMS)


def _starts_with_liaison_vowel(word: str) -> bool:
    w = word.lower().lstrip("«\"'(")
    if not w or w in _FORBIDDEN_LIAISON_TARGETS:
        return False
    if w[0] in _VOWEL_START_CHARS:
        return True
    if w.startswith("h"):
        if is_aspirated_h(w):
            return False
        return len(w) > 1 and w[1] in _VOWEL_START_CHARS
    return False


def _rule_g2p_single_word(word: str) -> List[str]:
    """Deterministic zero-dependency French orthographic-to-IPA converter."""
    w = unicodedata.normalize("NFC", word.lower().replace("’", "'"))
    if w in _FRENCH_EXCEPTIONS:
        return list(_FRENCH_EXCEPTIONS[w])

    # Handle French elisions like `l'ombre`, `d'une`, `qu'il`, `s'arrête`
    if "'" in w:
        head, tail = w.split("'", 1)
        head_map = {
            "l": ["l"], "d": ["d"], "j": ["ʒ"], "m": ["m"], "t": ["t"],
            "s": ["s"], "n": ["n"], "c": ["s"], "qu": ["k"], "jusqu": ["ʒ", "y", "s", "k"],
            "lorsqu": ["l", "ɔ", "ʁ", "s", "k"], "puisqu": ["p", "ɥ", "i", "s", "k"],
        }
        if head in head_map and tail:
            return head_map[head] + _rule_g2p_single_word(tail)

    if "-" in w:
        parts: List[str] = []
        for sub in w.split("-"):
            if sub:
                parts.extend(_rule_g2p_single_word(sub))
        return parts

    out: List[str] = []
    n = len(w)
    i = 0

    def next_is_consonant_or_end(idx: int) -> bool:
        if idx >= n:
            return True
        return w[idx] not in _VOWEL_START_CHARS

    while i < n:
        rem = w[i:]
        # Final silent -ent on verbs/words > 4 chars (simplified heuristic)
        if i == n - 3 and rem == "ent" and n >= 6:
            break
        # Trigraphs & nasal clusters
        if rem.startswith("eau"):
            out.append("o")
            i += 3
            continue
        if rem.startswith(("ain", "ein")) and next_is_consonant_or_end(i + 3):
            out.append("ɛ̃")
            i += 3
            continue
        if rem.startswith("oin") and next_is_consonant_or_end(i + 3):
            out.extend(["w", "ɛ̃"])
            i += 3
            continue
        if rem.startswith("ien") and next_is_consonant_or_end(i + 3):
            out.extend(["j", "ɛ̃"])
            i += 3
            continue
        if rem.startswith(("tion",)) and i > 0:
            out.extend(["s", "j", "ɔ̃"])
            i += 4
            continue
        if rem.startswith("ch"):
            out.append("ʃ")
            i += 2
            continue
        if rem.startswith("ph"):
            out.append("f")
            i += 2
            continue
        if rem.startswith("gn"):
            out.append("ɲ")
            i += 2
            continue
        if rem.startswith("qu"):
            out.append("k")
            i += 2
            continue
        if rem.startswith("gu") and i + 2 < n and w[i + 2] in "eiéèêëy":
            out.append("ɡ")
            i += 2
            continue
        if rem.startswith("ou") or rem.startswith("où") or rem.startswith("oû"):
            out.append("u")
            i += 2
            continue
        if rem.startswith("oi"):
            out.extend(["w", "a"])
            i += 2
            continue
        if rem.startswith("ui"):
            out.extend(["ɥ", "i"])
            i += 2
            continue
        if rem.startswith(("au",)):
            out.append("o")
            i += 2
            continue
        if rem.startswith(("eu", "œu", "oeu")):
            step = 3 if rem.startswith("oeu") else 2
            # Open œ before pronounced r/l/f/v, else ø
            out.append("œ" if (i + step < n and w[i + step] in "rlfv") else "ø")
            i += step
            continue
        if rem.startswith(("ai", "ei", "aî")):
            out.append("ɛ")
            i += 2
            continue
        if rem.startswith(("an", "am", "en", "em")) and next_is_consonant_or_end(i + 2) and not (i + 2 < n and w[i + 2] in "nm"):
            out.append("ɑ̃")
            i += 2
            continue
        if rem.startswith(("in", "im", "yn", "ym")) and next_is_consonant_or_end(i + 2) and not (i + 2 < n and w[i + 2] in "nm"):
            out.append("ɛ̃")
            i += 2
            continue
        if rem.startswith(("on", "om")) and next_is_consonant_or_end(i + 2) and not (i + 2 < n and w[i + 2] in "nm"):
            out.append("ɔ̃")
            i += 2
            continue
        if rem.startswith(("un", "um")) and next_is_consonant_or_end(i + 2) and not (i + 2 < n and w[i + 2] in "nm"):
            out.append("œ̃")
            i += 2
            continue
        if rem.startswith("er") and i + 2 == n and n >= 4:
            out.append("e")
            i += 2
            continue
        if rem.startswith("ez") and i + 2 == n:
            out.append("e")
            i += 2
            continue
        if rem.startswith("et") and i + 2 == n and n >= 3:
            out.append("ɛ")
            i += 2
            continue

        ch = w[i]
        # Collapse double consonants
        if i + 1 < n and w[i + 1] == ch and ch not in _VOWEL_START_CHARS:
            if ch == "s":
                out.append("s")
                i += 2
                continue
            i += 1
            continue

        # Silent final letters (French final d/t/s/x/z/p/g/e)
        if i == n - 1 and ch in "e":
            if n <= 2:
                out.append("ə")
            i += 1
            continue
        if i == n - 1 and ch in "dtszxpg" and n >= 3:
            i += 1
            continue

        # Context-dependent single letters
        if ch == "c":
            out.append("s" if (i + 1 < n and w[i + 1] in "eiéèêëy") else "k")
        elif ch == "ç":
            out.append("s")
        elif ch == "g":
            out.append("ʒ" if (i + 1 < n and w[i + 1] in "eiéèêëy") else "ɡ")
        elif ch == "s":
            intervocalic = (
                i > 0 and i + 1 < n
                and w[i - 1] in _VOWEL_START_CHARS
                and w[i + 1] in _VOWEL_START_CHARS
            )
            out.append("z" if intervocalic else "s")
        elif ch == "h":
            pass
        elif ch == "x":
            out.extend(["k", "s"])
        elif ch == "j":
            out.append("ʒ")
        elif ch == "r":
            out.append("ʁ")
        elif ch == "q":
            out.append("k")
        elif ch == "u" or ch in "ùûü":
            out.append("y")
        elif ch in "aàâä":
            out.append("a")
        elif ch == "é":
            out.append("e")
        elif ch in "èêë":
            out.append("ɛ")
        elif ch == "e":
            # Open ɛ in closed syllable (followed by 2 consonants or final consonant), else schwa
            if i + 2 < n and w[i + 1] not in _VOWEL_START_CHARS and w[i + 2] not in _VOWEL_START_CHARS:
                out.append("ɛ")
            elif i + 1 == n - 1 and w[i + 1] in "rlcf":
                out.append("ɛ")
            else:
                out.append("ə")
        elif ch in "iîïy":
            out.append("i")
        elif ch in "oôö":
            out.append("o" if (ch == "ô" or i == n - 1) else "ɔ")
        elif ch == "œ":
            out.append("œ")
        elif ch in "pbtdkfvzmnl":
            out.append(ch)
        elif ch == "w":
            out.append("w")
        i += 1

    return out if out else ["ə"]


def _find_espeak_binary() -> Optional[str]:
    found = shutil.which("espeak-ng") or shutil.which("espeak")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\eSpeak NG\espeak-ng.exe",
        r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


class FrenchG2P:
    """Pluggable French G2P: uses `espeak-ng` when installed, else built-in rule G2P.

    Uses an in-memory word cache + batched stdin calls to `espeak-ng` so phonemizing
    50,000 audiobook words takes ~2 seconds instead of spawning 50,000 processes.

    Supports explicit per-word IPA overrides (`phoneme_overrides`) supplied by the DAG
    or an upstream LLM director for rare proper nouns and literary liaisons.
    """

    def __init__(
        self,
        backend: str = "auto",
        phoneme_overrides: Optional[Dict[str, Sequence[str]]] = None,
        language: str = "fr",
    ) -> None:
        self.language = language
        self.espeak_voice = "fr" if language.startswith("fr") else "en-us"
        self.espeak_bin = _find_espeak_binary()
        if backend == "auto":
            self.backend = "espeak" if self.espeak_bin else "rules"
        elif backend == "espeak":
            if not self.espeak_bin:
                raise RuntimeError("espeak-ng requested but not found on PATH or Program Files.")
            self.backend = "espeak"
        elif backend == "rules":
            self.backend = "rules"
        else:
            raise ValueError(f"Unknown G2P backend: {backend}")
        self.overrides: Dict[str, Tuple[str, ...]] = (
            dict(_FRENCH_ESPEAK_FIXES) if self.language.startswith("fr") else {}
        )
        for k, v in (phoneme_overrides or {}).items():
            self.overrides[k.lower()] = tuple(v)
        self._espeak_cache: Dict[str, Tuple[str, ...]] = {}

    def _populate_espeak_cache(self, words: Sequence[str]) -> None:
        assert self.espeak_bin is not None
        missing = []
        seen = set()
        for w in words:
            k = w.lower()
            if k not in self._espeak_cache and k not in seen:
                seen.add(k)
                missing.append(w)
        if not missing:
            return
        # Terminate each word with `.\n` so espeak-ng --stdin preserves 1 line per word with
        # zero cross-line liaison AND strictly passes UTF-8 via stdin (never Windows CLI args,
        # which corrupt French `œ` in cœur/œil/sœur/œuvre/bœuf!).
        for i in range(0, len(missing), 200):
            chunk = missing[i : i + 200]
            payload = "".join(f"{w}.\n" for w in chunk)
            proc = subprocess.run(
                [self.espeak_bin, "-q", "-v", self.espeak_voice, "--ipa=3", "--stdin"],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if len(lines) == len(chunk):
                for w, ipa_line in zip(chunk, lines):
                    phones = _normalize_espeak_ipa(ipa_line, language=self.language)
                    self._espeak_cache[w.lower()] = tuple(phones) if phones else tuple(_rule_g2p_single_word(w))
            else:
                for w in chunk:
                    p = subprocess.run(
                        [self.espeak_bin, "-q", "-v", self.espeak_voice, "--ipa=3", "--stdin"],
                        input=f"{w}.\n",
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=True,
                    )
                    phones = _normalize_espeak_ipa(p.stdout.strip(), language=self.language)
                    self._espeak_cache[w.lower()] = tuple(phones) if phones else tuple(_rule_g2p_single_word(w))

    def phonemize_words(
        self,
        text: str,
        word_overrides: Optional[Dict[str, Sequence[str]]] = None,
    ) -> List[WordPhonemes]:
        """Split text into words with exact IPA phoneme lists + liaison & French typography handling."""
        merged_overrides = dict(self.overrides)
        if word_overrides:
            for k, v in word_overrides.items():
                merged_overrides[k.lower()] = tuple(v)

        norm_text = verbalize_french_numbers(text) if self.language.startswith("fr") else text
        matches = list(_WORD_PUNCT_RE.finditer(norm_text))
        if self.backend == "espeak" and matches:
            to_query = [
                m.group(1) for m in matches
                if m.group(1).lower().replace("’", "'") not in merged_overrides
            ]
            if to_query:
                self._populate_espeak_cache(to_query)

        result: List[WordPhonemes] = []

        for idx, m in enumerate(matches):
            surface = m.group(1)
            punct = "".join(ch for ch in m.group(2) if ch in ",.;:?!…")
            low = surface.lower().replace("’", "'")

            if low in merged_overrides:
                phones = list(merged_overrides[low])
            elif self.backend == "espeak":
                phones = list(self._espeak_cache.get(surface.lower()) or _rule_g2p_single_word(surface))
            else:
                phones = _rule_g2p_single_word(surface)

            # Apply obligatory French liaison if no intervening punctuation blocks it.
            if self.language.startswith("fr") and not punct and idx + 1 < len(matches):
                next_surface = matches[idx + 1].group(1)
                liaison = _LIAISON_TRIGGERS.get(low)
                if liaison and _starts_with_liaison_vowel(next_surface):
                    if low in ("six", "dix") and phones and phones[-1] == "s":
                        phones[-1] = "z"
                    elif not phones or phones[-1] != liaison:
                        phones.append(liaison)

            result.append(
                WordPhonemes(
                    word_index=idx,
                    surface=surface,
                    phonemes=tuple(phones),
                    trailing_punct=punct,
                )
            )
        return result


@dataclass(frozen=True)
class LexicalProjection:
    """Output of projecting rich literary acting cues onto canonical Track B axes."""

    emotion: np.ndarray     # shape (6,), sums to 1.0
    vocal_mode: np.ndarray  # shape (6,), multi-label in [0, 1]
    pace_scale: float       # multiplier around 1.0
    breath_bias: float      # [0, 1] tendency to insert <breath> before/mid clause


# Rich French + English acting lexicon projected onto canonical Track B primitives.
_LEXICAL_RULES: Dict[str, Dict[str, object]] = {
    # Shouting / roaring / barking -> shout + anger/urgency
    "cri": {"vocal_mode": {"shout": 0.90}, "pace": 1.05},
    "crie": {"vocal_mode": {"shout": 0.90}, "pace": 1.05},
    "hurle": {"emotion": {"anger": 0.70, "fear": 0.20}, "vocal_mode": {"shout": 1.00, "gravel": 0.40}, "pace": 1.08},
    "hurla": {"emotion": {"anger": 0.70, "fear": 0.20}, "vocal_mode": {"shout": 1.00, "gravel": 0.40}, "pace": 1.08},
    "aboie": {"emotion": {"anger": 0.85}, "vocal_mode": {"shout": 0.95, "gravel": 0.55}, "pace": 1.14},
    "aboya": {"emotion": {"anger": 0.85}, "vocal_mode": {"shout": 0.95, "gravel": 0.55}, "pace": 1.14},
    "interjette": {"emotion": {"tense": 0.60, "anger": 0.35}, "vocal_mode": {"shout": 0.75}, "pace": 1.12},
    "rugit": {"emotion": {"anger": 0.95}, "vocal_mode": {"shout": 1.00, "gravel": 0.80}, "pace": 0.96},
    "gronda": {"emotion": {"anger": 0.75, "tense": 0.25}, "vocal_mode": {"gravel": 0.85}, "pace": 0.92},
    "gronde": {"emotion": {"anger": 0.75, "tense": 0.25}, "vocal_mode": {"gravel": 0.85}, "pace": 0.92},
    "shout": {"vocal_mode": {"shout": 0.95}, "pace": 1.06},
    "shouts": {"vocal_mode": {"shout": 0.95}, "pace": 1.06},
    # Whispering / hushed / intimate
    "murmure": {"vocal_mode": {"whisper": 0.85, "breathy": 0.45}, "pace": 0.92},
    "murmura": {"vocal_mode": {"whisper": 0.85, "breathy": 0.45}, "pace": 0.92},
    "chuchote": {"vocal_mode": {"whisper": 0.95, "breathy": 0.65}, "pace": 0.90},
    "chuchota": {"vocal_mode": {"whisper": 0.95, "breathy": 0.65}, "pace": 0.90},
    "souffle": {"vocal_mode": {"whisper": 0.70, "breathy": 0.85}, "pace": 0.94, "breath": 0.65},
    "souffla": {"vocal_mode": {"whisper": 0.70, "breathy": 0.85}, "pace": 0.94, "breath": 0.65},
    "whisper": {"vocal_mode": {"whisper": 0.95, "breathy": 0.60}, "pace": 0.90},
    # Trembling / quavering / panting (e.g., "voix chevrotante et haletante")
    "chevrotante": {"emotion": {"fear": 0.60, "sad": 0.25}, "vocal_mode": {"tremor": 0.95}, "pace": 0.95},
    "chevrotant": {"emotion": {"fear": 0.60, "sad": 0.25}, "vocal_mode": {"tremor": 0.95}, "pace": 0.95},
    "tremblante": {"emotion": {"fear": 0.70}, "vocal_mode": {"tremor": 0.90}, "pace": 1.04},
    "tremblant": {"emotion": {"fear": 0.70}, "vocal_mode": {"tremor": 0.90}, "pace": 1.04},
    "haletante": {"emotion": {"fear": 0.50, "tense": 0.45}, "vocal_mode": {"breathy": 0.95}, "pace": 1.18, "breath": 0.90},
    "haletant": {"emotion": {"fear": 0.50, "tense": 0.45}, "vocal_mode": {"breathy": 0.95}, "pace": 1.18, "breath": 0.90},
    "essouffle": {"emotion": {"tense": 0.60}, "vocal_mode": {"breathy": 0.90}, "pace": 1.16, "breath": 0.85},
    "panting": {"emotion": {"tense": 0.55}, "vocal_mode": {"breathy": 0.95}, "pace": 1.18, "breath": 0.90},
    # Core emotions & stances
    "peur": {"emotion": {"fear": 0.95}, "pace": 1.08, "breath": 0.35},
    "terrifie": {"emotion": {"fear": 1.00}, "vocal_mode": {"tremor": 0.65, "breathy": 0.50}, "pace": 1.12, "breath": 0.55},
    "panique": {"emotion": {"fear": 0.95, "tense": 0.30}, "vocal_mode": {"breathy": 0.60, "tremor": 0.50}, "pace": 1.20, "breath": 0.65},
    "fear": {"emotion": {"fear": 0.95}, "pace": 1.08},
    "colere": {"emotion": {"anger": 0.95}, "vocal_mode": {"gravel": 0.35}, "pace": 1.05},
    "rage": {"emotion": {"anger": 1.00}, "vocal_mode": {"shout": 0.75, "gravel": 0.65}, "pace": 1.08},
    "anger": {"emotion": {"anger": 0.95}, "pace": 1.05},
    "triste": {"emotion": {"sad": 0.90}, "pace": 0.88},
    "sanglot": {"emotion": {"sad": 0.95}, "vocal_mode": {"tremor": 0.75, "breathy": 0.70}, "pace": 0.85, "breath": 0.70},
    "brisee": {"emotion": {"sad": 0.80}, "vocal_mode": {"tremor": 0.60, "gravel": 0.50, "breathy": 0.55}, "pace": 0.86},
    "tendu": {"emotion": {"tense": 0.90}, "pace": 1.04},
    "tendue": {"emotion": {"tense": 0.90}, "pace": 1.04},
    "menacant": {"emotion": {"tense": 0.60, "anger": 0.45}, "vocal_mode": {"gravel": 0.65}, "pace": 0.86},
    "glace": {"emotion": {"tense": 0.65, "ironic": 0.25}, "pace": 0.88},
    "froid": {"emotion": {"tense": 0.50}, "pace": 0.90},
    "ironique": {"emotion": {"ironic": 0.95}, "pace": 0.98},
    "sarcasme": {"emotion": {"ironic": 0.95, "anger": 0.20}, "pace": 0.96},
    "sarcastique": {"emotion": {"ironic": 0.95, "anger": 0.20}, "pace": 0.96},
    "narquois": {"emotion": {"ironic": 0.95}, "pace": 0.96},
    "rocailleux": {"vocal_mode": {"gravel": 0.90}},
    "rocailleuse": {"vocal_mode": {"gravel": 0.90}},
    "rauque": {"vocal_mode": {"gravel": 0.85}},
    "pose": {"pace": 0.86},
    "posee": {"pace": 0.86},
    "lent": {"pace": 0.82},
    "lente": {"pace": 0.82},
    "chaleureux": {"emotion": {"warm": 0.90}, "pace": 0.96},
    "chaleureuse": {"emotion": {"warm": 0.90}, "pace": 0.96},
    "tendre": {"emotion": {"warm": 0.95}, "pace": 0.90},
    "souriant": {"emotion": {"warm": 0.90}, "pace": 1.00},
    "sourire": {"emotion": {"warm": 0.90}, "pace": 1.00},
    "joyeux": {"emotion": {"warm": 0.95}, "pace": 1.06},
    "joyeuse": {"emotion": {"warm": 0.95}, "pace": 1.06},
    "warm": {"emotion": {"warm": 0.95}, "pace": 0.96},
    "happy": {"emotion": {"warm": 0.95}, "pace": 1.04},
}

_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}
_MODE_IDX = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s.lower())
        if unicodedata.category(c) != "Mn"
    )


class LexicalDirector:
    """Projects free-form French/English stage directions onto canonical Track B vectors.

    Example:
        `"cri de peur, voix chevrotante et haletante"` ->
        `emotion` peaking on `fear`, `vocal_mode` combining `shout + tremor + breathy`.
    """

    def project(
        self,
        cues: str | Sequence[str],
        base_emotion: Optional[str] = None,
    ) -> LexicalProjection:
        if isinstance(cues, str):
            tokens = re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ]+", cues)
        else:
            tokens = []
            for item in cues:
                tokens.extend(re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ]+", item))

        emo = np.zeros(len(EMOTION_AXES), dtype=np.float32)
        mode = np.zeros(len(VOCAL_MODE_AXES), dtype=np.float32)
        pace_scales: List[float] = []
        breath_bias = 0.0

        if base_emotion:
            be = self._map_liseor_bucket(base_emotion)
            for k, v in be.get("emotion", {}).items():
                emo[_EMO_IDX[k]] = max(emo[_EMO_IDX[k]], float(v))
            for k, v in be.get("vocal_mode", {}).items():
                mode[_MODE_IDX[k]] = max(mode[_MODE_IDX[k]], float(v))

        for raw_tok in tokens:
            norm = _strip_accents(raw_tok)
            rule = _LEXICAL_RULES.get(norm)
            if rule is None:
                continue
            for k, v in rule.get("emotion", {}).items():
                emo[_EMO_IDX[k]] = max(emo[_EMO_IDX[k]], float(v))
            for k, v in rule.get("vocal_mode", {}).items():
                mode[_MODE_IDX[k]] = max(mode[_MODE_IDX[k]], float(v))
            if "pace" in rule:
                pace_scales.append(float(rule["pace"]))
            if "breath" in rule:
                breath_bias = max(breath_bias, float(rule["breath"]))

        # Normalize emotion simplex (default to neutral if nothing fired).
        emo_sum = float(emo.sum())
        if emo_sum <= 1e-6:
            emo[_EMO_IDX["neutral"]] = 1.0
        else:
            emo /= emo_sum

        # Set `normal` mode complement if no extreme delivery mode fired.
        max_non_normal = float(mode[1:].max()) if len(mode) > 1 else 0.0
        mode[_MODE_IDX["normal"]] = max(0.0, 1.0 - max_non_normal)

        pace = float(np.mean(pace_scales)) if pace_scales else 1.0
        return LexicalProjection(
            emotion=emo,
            vocal_mode=mode,
            pace_scale=float(np.clip(pace, 0.70, 1.40)),
            breath_bias=float(np.clip(breath_bias, 0.0, 1.0)),
        )

    @staticmethod
    def _map_liseor_bucket(bucket: str) -> Dict[str, Dict[str, float]]:
        b = bucket.strip().lower()
        mapping: Dict[str, Dict[str, Dict[str, float]]] = {
            "neutral": {"emotion": {"neutral": 1.0}},
            "ominous": {"emotion": {"tense": 0.7, "fear": 0.3}},
            "tense": {"emotion": {"tense": 1.0}},
            "whisper": {"emotion": {"tense": 0.4, "neutral": 0.6}, "vocal_mode": {"whisper": 0.9, "breathy": 0.5}},
            "ironic": {"emotion": {"ironic": 1.0}},
            "fear": {"emotion": {"fear": 1.0}},
            "anger": {"emotion": {"anger": 1.0}},
            "sad": {"emotion": {"sad": 1.0}},
            "warm": {"emotion": {"warm": 1.0}},
            "happy": {"emotion": {"warm": 1.0}},
            "cold": {"emotion": {"tense": 0.6, "neutral": 0.4}},
        }
        return mapping.get(b, {"emotion": {"neutral": 1.0}})
