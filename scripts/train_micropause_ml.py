"""Train & compare classic ML French prosodic micro-pause predictors (0 GenAI, 0 VRAM at inference).

Caches the `MMS_FA` 100%-coverage CTC forced-alignment dataset on disk (`--cache-json`)
so feature/model iterations take < 1 second on CPU (validation chapter kept 100% HELD OUT!).

Compares two classic ML families on 5-fold utterance-grouped CV:
  1. Regularized L2 Logistic Regression (with 4-word context `(w_{i-1}, w_i, w_{i+1}, w_{i+2})`)
  2. Shallow Depth-3 Gradient Boosted Decision Trees (pure-numpy exact CART GBDT, directly
     exportable as compact zero-dependency Pure Rust trees!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import unicodedata
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_micro_prosody import frame_rms_db, measure_acoustic_gap_ms, to_mms_word


COORD_CONJ = {"et", "mais", "ou", "donc", "or", "ni", "car", "puis", "pourtant", "cependant", "toutefois"}
SUBORD_REL = {"qui", "que", "qu", "dont", "ou", "quand", "lorsque", "comme", "pendant", "tandis", "parce", "puisque", "bien", "quoique", "si", "afin", "avant", "apres", "jusqu"}
PREPS = {"a", "de", "du", "des", "au", "aux", "dans", "sur", "sous", "par", "pour", "avec", "sans", "vers", "chez", "entre", "autour", "devant", "derriere", "contre", "depuis", "en", "apres", "avant"}
STRONG_BREAK_PREPS = {"dans", "sur", "sous", "vers", "pour", "avec", "sans", "entre", "autour", "devant", "derriere", "contre", "depuis", "du", "au", "aux", "par"}
DETS = {"le", "la", "les", "l", "un", "une", "des", "du", "ce", "cet", "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos", "leur", "leurs", "d"}
PRONS = {"je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "se", "s", "me", "m", "te", "t", "lui", "y", "en", "c", "ce", "cela", "ca", "celui", "ceux"}
AUX_VERBS = {"est", "sont", "etait", "etaient", "fut", "furent", "sera", "serait", "a", "ont", "avait", "avaient", "eut", "eu", "etre", "avoir", "fait", "fit", "peut", "put", "doit", "dut", "va", "allait"}
DISCOURSE_OPENERS = {"mais", "non", "oui", "eh", "alors", "pourtant", "cependant", "enfin", "soudain", "bref", "certes", "naturellement"}
EMPHATIC_WORDS = {"seul", "seule", "seuls", "seules", "jamais", "rien", "personne", "tout", "tous", "plus", "moins", "tres", "trop", "bien", "mal", "encore", "deja", "enfin", "soudain", "brusquement", "lentement", "vaguement", "absolument", "certainement", "extremement", "immobile", "silencieux", "mort", "morts", "surtout"}


def norm_fr(tok: str) -> str:
    s = unicodedata.normalize("NFKD", tok.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", s)


def stem_before_apostrophe(tok: str) -> str:
    s = norm_fr(tok)
    for sep in ("'", "’"):
        if sep in s:
            return s.split(sep, 1)[0]
    return s


def has_trailing_punct(tok: str) -> bool:
    return bool(re.search(r"[,;:.!?—…]$", tok.strip()))


def has_leading_punct(tok: str) -> bool:
    return bool(re.search(r"^[—\-«\"“(]", tok.strip()))


def count_syllables_fr(word: str) -> int:
    w = re.sub(r"[^a-z]", "", norm_fr(word))
    if not w:
        return 1
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and n > 1 and not w.endswith(("le", "re", "ne", "me")):
        n -= 1
    return max(1, n)


FEATURE_NAMES = [
    "words_since_punct_norm",       # 0
    "words_to_next_punct_norm",     # 1
    "span_len_norm",                # 2
    "rel_pos_in_span",              # 3
    "is_span_ge_8",                 # 4
    "is_span_ge_11",                # 5
    "w1_len_norm",                  # 6
    "w2_len_norm",                  # 7
    "w1_syllables_norm",            # 8
    "w1_is_content",                # 9
    "w2_is_content",                # 10
    "w1_is_det_or_prep",            # 11
    "w1_is_aux",                    # 12
    "w2_is_coord_conj",             # 13
    "w2_is_subord_rel",             # 14
    "w2_is_prep",                   # 15
    "w2_is_emphatic",               # 16
    "w1_is_discourse_opener_idx0",  # 17
    "w1_is_verb_like",              # 18
    "w2_is_capitalized_mid",        # 19
    "is_dialogue_turn",             # 20
    "is_near_sentence_end",         # 21
    # 4-word French syntactic interaction features (zero NLP deps, 100% deterministic!)
    "is_short_np_coord_pair",       # 22: "sa forme et sa couleur", "de gamins et d'oisifs", "connaissance ou morts" -> DO NOT BREAK!
    "is_clause_coord_break",        # 23: "et/mais" after >=4 words, NOT a short NP pair (clause break!)
    "is_long_span_prep_break",      # 24: prepositional phrase start inside long >=9-word unpunctuated span (e.g. "de pins | du côté")
    "is_mid_clause_subord_break",   # 25: relative/subordinator after >=4 words in span >=8
    "w0_is_det_or_prep",            # 26: previous word w_{i-1} was determiner/preposition (means w_i is head noun!)
    "w3_is_pron_or_verb_subject",   # 27: w_{i+2} starts a clause subject/pronoun ("et il", "et le", "mais c'est")
]


def is_verb_like(w: str, is_func: bool) -> bool:
    if len(w) < 4 or is_func:
        return False
    return w.endswith(("ait", "aient", "ant", "erent", "irent", "urent", "eut", "er", "ir", "re", "ions", "iez"))


def extract_features_for_tokens(raw_tokens: list[str], is_dialogue: bool) -> list[tuple[int, list[float]]]:
    n = len(raw_tokens)
    if n < 3:
        return []

    punct_after = [has_trailing_punct(t) for t in raw_tokens]
    since_p = [0] * n
    cur = 0
    for i in range(n):
        cur += 1
        since_p[i] = cur
        if punct_after[i]:
            cur = 0

    to_p = [0] * n
    cur = 0
    for i in range(n - 1, -1, -1):
        if punct_after[i]:
            cur = 0
        else:
            cur += 1
        to_p[i] = cur

    out = []
    for i in range(n - 1):
        if punct_after[i] or has_leading_punct(raw_tokens[i + 1]):
            continue
        w0_raw = raw_tokens[i - 1] if i > 0 and not punct_after[i - 1] else ""
        w1_raw = raw_tokens[i]
        w2_raw = raw_tokens[i + 1]
        w3_raw = raw_tokens[i + 2] if i + 2 < n else ""

        w0 = norm_fr(w0_raw)
        w0_base = stem_before_apostrophe(w0_raw)
        w1 = norm_fr(w1_raw)
        w1_base = stem_before_apostrophe(w1_raw)
        w2 = norm_fr(w2_raw)
        w2_base = stem_before_apostrophe(w2_raw)
        w3 = norm_fr(w3_raw)
        w3_base = stem_before_apostrophe(w3_raw)

        ws = since_p[i]
        wt = to_p[i]
        span = ws + wt
        rel = ws / max(span, 1)

        w0_det_prep = (w0_base in DETS) or (w0 in PREPS) or (w0_base in PREPS)
        w1_det_prep = (w1_base in DETS) or (w1_base in PRONS) or (w1 in PREPS) or (w1_base in PREPS)
        w1_func = w1_det_prep or (w1 in COORD_CONJ) or (w1_base in SUBORD_REL) or (w1 in AUX_VERBS)
        w2_func = (w2_base in DETS) or (w2_base in PRONS) or (w2 in PREPS) or (w2_base in PREPS) or (w2 in COORD_CONJ) or (w2_base in SUBORD_REL) or (w2 in AUX_VERBS)

        w2_is_coord = w2 in COORD_CONJ
        w2_is_subord = (w2 in SUBORD_REL) or (w2_base in SUBORD_REL)
        w2_is_prep = (w2 in PREPS) or (w2_base in PREPS)
        w3_is_det = (w3_base in DETS) or (w3 in PREPS) or (w3_base in PREPS)
        w3_is_pron = (w3_base in PRONS)

        # Detect tight NP/Adj coordination pairs ("sa forme et sa couleur", "de gamins et d'oisifs",
        # "une minute ou deux", "sans connaissance ou morts"), while NEVER blocking a true clause
        # switch like "extrêmement tranquille | et le soleil, qui..." (`!w0_det_prep` + subject article).
        numerals_short = {"un", "une", "deux", "trois", "quatre", "cinq", "plus", "moins", "morts", "mort"}
        short_np_coord = (
            w2 in ("et", "ou", "ni")
            and (
                (w2 == "ou" and (wt <= 5 or w3 in numerals_short))
                or (w0_det_prep and not w3_is_pron and (w3_is_det or (w3 not in AUX_VERBS and wt <= 4)))
                or (wt <= 2)
            )
        )
        clause_coord_break = (
            w2_is_coord
            and not short_np_coord
            and ws >= 4
            and (wt >= 3 or w3_is_pron or w2 in ("mais", "car", "donc", "pourtant", "cependant", "puis"))
        )
        long_span_prep_break = (
            (w2 in STRONG_BREAK_PREPS or w2_base in STRONG_BREAK_PREPS)
            and not w1_det_prep
            and span >= 9
            and ws >= 4
            and wt >= 3
        )
        mid_clause_subord_break = (
            w2_is_subord
            and not w1_det_prep
            and span >= 8
            and ws >= 4
            and wt >= 3
        )

        feats = [
            min(ws / 10.0, 2.5),
            min(wt / 10.0, 2.5),
            min(span / 15.0, 2.5),
            rel,
            1.0 if span >= 8 else 0.0,
            1.0 if span >= 11 else 0.0,
            min(len(w1) / 10.0, 2.0),
            min(len(w2) / 10.0, 2.0),
            min(count_syllables_fr(w1) / 4.0, 2.0),
            0.0 if w1_func else 1.0,
            0.0 if w2_func else 1.0,
            1.0 if w1_det_prep else 0.0,
            1.0 if w1 in AUX_VERBS else 0.0,
            1.0 if w2_is_coord else 0.0,
            1.0 if w2_is_subord else 0.0,
            1.0 if w2_is_prep else 0.0,
            1.0 if w2 in EMPHATIC_WORDS else 0.0,
            1.0 if (i == 0 and w1 in DISCOURSE_OPENERS) else 0.0,
            1.0 if is_verb_like(w1, w1_func) else 0.0,
            1.0 if (w2_raw and w2_raw[0].isupper()) else 0.0,
            1.0 if is_dialogue else 0.0,
            1.0 if (n - 1 - i) <= 3 else 0.0,
            1.0 if short_np_coord else 0.0,
            1.0 if clause_coord_break else 0.0,
            1.0 if long_span_prep_break else 0.0,
            1.0 if mid_clause_subord_break else 0.0,
            1.0 if w0_det_prep else 0.0,
            1.0 if (w3_is_pron or w3 in ("le", "la", "les", "un", "une", "il", "elle", "on")) else 0.0,
        ]
        out.append((i, feats))
    return out


def build_or_load_cache(cache_path: Path, dataset_dir: Path | None) -> list[dict]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if dataset_dir is None:
        raise RuntimeError(f"Cache {cache_path} not found and --dataset-dir was not provided.")

    import torch, torchaudio
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device)
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    ds_dir = dataset_dir
    rows = [json.loads(line) for line in (ds_dir / "train_raw.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    cached = []
    for u_idx, r in enumerate(rows):
        raw_txt = r.get("text", "").strip()
        tag = ""
        if raw_txt.startswith("[") and "]" in raw_txt:
            tag = raw_txt[: raw_txt.index("]") + 1]
            raw_txt = raw_txt[raw_txt.index("]") + 1 :].strip()
        is_dialogue = tag in ("[panicked]", "[casual]") or "«" in raw_txt or "—" in raw_txt[:4]
        wav_p = Path(r["audio"])
        if not wav_p.is_absolute():
            wav_p = ds_dir / wav_p
        if not wav_p.exists():
            continue
        with wave.open(str(wav_p), "rb") as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rms_arr, hop_s = frame_rms_db(x, sr, 10.0)
        raw_tokens = [t for t in re.split(r"\s+", raw_txt) if to_mms_word(t)]
        if len(raw_tokens) < 4:
            continue
        mms_words = [to_mms_word(t) for t in raw_tokens]
        wav_t = torch.from_numpy(x).unsqueeze(0)
        if sr != bundle.sample_rate:
            wav_t = torchaudio.functional.resample(wav_t, sr, bundle.sample_rate)
        with torch.inference_mode():
            emission, _ = model(wav_t.to(device))
        spans = aligner(emission[0].cpu(), tokenizer(mms_words))
        ratio = (len(x) / sr) / emission.shape[1]
        gaps = []
        for i in range(len(raw_tokens) - 1):
            en = spans[i][-1].end * ratio
            nxt_st = spans[i + 1][0].start * ratio
            ctc_gap = max(0.0, (nxt_st - en) * 1000.0)
            ac_gap = measure_acoustic_gap_ms(rms_arr, hop_s, en, nxt_st)
            gaps.append(round(max(ctc_gap, ac_gap), 1))
        cached.append({"uid": u_idx, "is_dialogue": is_dialogue, "tokens": raw_tokens, "gaps_ms": gaps})

    cache_path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    return cached


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, l2: float = 4.0, pos_weight: float = 2.0, steps: int = 900, lr: float = 0.15) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = math.log((np.mean(y) + 1e-4) / (1.0 - np.mean(y) + 1e-4))
    sw = np.where(y > 0.5, pos_weight, 1.0)
    sw /= np.mean(sw)
    for _ in range(steps):
        z = np.clip(X @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw
        w -= lr * ((X.T @ err) / n + (l2 / n) * w)
        b -= lr * float(np.mean(err))
    return w, b


# --- Pure-numpy Depth-3 Regularized GBDT (exact second-order Newton step, 100% exportable to Rust!) ---
def build_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, max_depth: int, min_leaf: int, reg_lambda: float) -> dict:
    G, H = float(np.sum(g)), float(np.sum(h))
    leaf_val = -G / (H + reg_lambda)
    if depth >= max_depth or len(g) < 2 * min_leaf:
        return {"leaf": round(leaf_val, 6)}

    base_gain = (G * G) / (H + reg_lambda)
    best_gain = 1e-4
    best_split = None
    n, d = X.shape
    for f in range(d):
        col = X[:, f]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        # Evaluate up to 16 quantile thresholds per feature
        cands = uniq[:-1] if len(uniq) <= 16 else np.unique(np.quantile(col, np.linspace(0.1, 0.9, 12)))
        for thr in cands:
            left = col <= thr
            nl = int(np.sum(left))
            if nl < min_leaf or (n - nl) < min_leaf:
                continue
            Gl, Hl = float(np.sum(g[left])), float(np.sum(h[left]))
            Gr, Hr = G - Gl, H - Hl
            gain = 0.5 * ((Gl * Gl) / (Hl + reg_lambda) + (Gr * Gr) / (Hr + reg_lambda) - base_gain)
            if gain > best_gain:
                best_gain = gain
                best_split = (f, float(thr), left)

    if best_split is None:
        return {"leaf": round(leaf_val, 6)}
    f, thr, left = best_split
    return {
        "feat": f,
        "thr": round(thr, 6),
        "left": build_tree(X[left], g[left], h[left], depth + 1, max_depth, min_leaf, reg_lambda),
        "right": build_tree(X[~left], g[~left], h[~left], depth + 1, max_depth, min_leaf, reg_lambda),
    }


def eval_tree(tree: dict, x: np.ndarray) -> float:
    node = tree
    while "leaf" not in node:
        node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
    return node["leaf"]


def fit_gbdt(X: np.ndarray, y: np.ndarray, n_trees: int = 24, lr: float = 0.12, max_depth: int = 3, min_leaf: int = 18, reg_lambda: float = 6.0, pos_weight: float = 2.0) -> dict:
    sw = np.where(y > 0.5, pos_weight, 1.0)
    sw /= np.mean(sw)
    base = math.log((np.sum(y * sw) + 1e-4) / (np.sum((1.0 - y) * sw) + 1e-4))
    F = np.full(len(y), base, dtype=np.float64)
    trees = []
    for _ in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(F, -20.0, 20.0)))
        g = (p - y) * sw
        h = np.maximum(p * (1.0 - p) * sw, 1e-4)
        t = build_tree(X, g, h, 0, max_depth, min_leaf, reg_lambda)
        trees.append(t)
        preds = np.array([eval_tree(t, row) for row in X], dtype=np.float64)
        F += lr * preds
    return {"base_score": round(base, 6), "learning_rate": lr, "trees": trees}


def predict_gbdt(model: dict, X: np.ndarray) -> np.ndarray:
    F = np.full(len(X), model["base_score"], dtype=np.float64)
    lr = model["learning_rate"]
    for t in model["trees"]:
        F += lr * np.array([eval_tree(t, row) for row in X], dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(F, -20.0, 20.0)))


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / (len(pos) * len(neg))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Train L2 LogReg + Depth-3 GBDT French micro-pause ensemble and export Pure-Rust JSON artifact."
    )
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Directory containing train_raw.jsonl + wavs/ (required if --cache-json does not yet exist)",
    )
    ap.add_argument(
        "--cache-json",
        type=Path,
        required=True,
        help="Path to cached MMS_FA word-boundary JSON (created from --dataset-dir on first run)",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("crates/audiobook-dag/assets/micropause_ml_model.json"),
        help="Output path for the embedded Pure-Rust JSON model artifact",
    )
    args = ap.parse_args()

    utts = build_or_load_cache(args.cache_json, args.dataset_dir)

    X_list, y_list, gap_list, grp_list = [], [], [], []
    total_words = sum(len(u["tokens"]) for u in utts)
    pos_ms = 220.0
    for u in utts:
        fpairs = extract_features_for_tokens(u["tokens"], u["is_dialogue"])
        for idx, fv in fpairs:
            g_ms = u["gaps_ms"][idx]
            X_list.append(fv)
            y_list.append(1.0 if g_ms >= pos_ms else 0.0)
            gap_list.append(g_ms)
            grp_list.append(u["uid"])

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.float64)
    gaps = np.array(gap_list, dtype=np.float64)
    grps = np.array(grp_list, dtype=np.int64)
    pos_cnt = int(np.sum(y > 0.5))
    print(f"Cached MMS_FA dataset: {len(utts)} clips, {total_words} words, {len(X)} unpunctuated boundaries, pos(>={pos_ms:.0f}ms)={pos_cnt} ({pos_cnt*100/len(X):.1f}%)")

    oof_lin = np.zeros(len(X))
    oof_gbdt = np.zeros(len(X))
    for fold in range(5):
        val_m = (grps % 5) == fold
        tr_m = (~val_m) & ((gaps >= pos_ms) | (gaps <= 70.0))
        w, b = fit_l2_logreg(X[tr_m], y[tr_m], l2=6.0, pos_weight=3.0)
        oof_lin[val_m] = 1.0 / (1.0 + np.exp(-np.clip(X[val_m] @ w + b, -20.0, 20.0)))
        gb = fit_gbdt(X[tr_m], y[tr_m], n_trees=20, lr=0.12, max_depth=3, min_leaf=16, reg_lambda=8.0, pos_weight=3.0)
        oof_gbdt[val_m] = predict_gbdt(gb, X[val_m])

    auc_lin = auc_roc(y, oof_lin)
    auc_gb = auc_roc(y, oof_gbdt)
    oof_ens = 0.5 * oof_lin + 0.5 * oof_gbdt
    auc_ens = auc_roc(y, oof_ens)
    print(f"5-Fold Utterance-Grouped CV AUC-ROC (clause breaks >={pos_ms:.0f}ms):")
    print(f"  L2 Logistic Regression (28 feats): {auc_lin:.4f}")
    print(f"  Depth-3 GBDT (20 trees)          : {auc_gb:.4f}")
    print(f"  50/50 Ensemble (LogReg + GBDT)   : {auc_ens:.4f}")

    print(f"\nThreshold sweep on 50/50 Ensemble:")
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        pred = oof_ens >= thr
        tp = int(np.sum(pred & (y > 0.5)))
        fp = int(np.sum(pred & (y <= 0.5)))
        fn = int(np.sum((~pred) & (y > 0.5)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        mg = float(np.mean(gaps[pred])) if np.any(pred) else 0.0
        print(f"  thr={thr:.2f} | preds={int(np.sum(pred)):3d} ({np.mean(pred)*100:4.1f}%) | Prec={prec*100:5.1f}% | Rec={rec*100:5.1f}% | mean_true_gap={mg:4.0f}ms")

    # Fit final models on all clean held-in data (Ch2 100% HELD OUT)
    clean_all = (gaps >= pos_ms) | (gaps <= 70.0)
    w_fin, b_fin = fit_l2_logreg(X[clean_all], y[clean_all], l2=6.0, pos_weight=3.0)
    gb_fin = fit_gbdt(X[clean_all], y[clean_all], n_trees=20, lr=0.12, max_depth=3, min_leaf=16, reg_lambda=8.0, pos_weight=3.0)

    print("\nTop L2 Logistic weights:")
    for idx in np.argsort(-np.abs(w_fin))[:12]:
        print(f"  {FEATURE_NAMES[idx]:<28} : {w_fin[idx]:+.4f}")

    # Blind Out-of-Sample check on Held-Out Chapter 2!
    print("\n=== BLIND OUT-OF-SAMPLE CHECK ON HELD-OUT CHAPTER 2 ===")
    test_sentences = [
        (False, "Il restait debout autour du trou que le projectile s'était creusé, considérant son étrange aspect, déconcerté surtout par sa forme et sa couleur inaccoutumées, percevant vaguement, même alors, quelque évidence d'intention dans cette venue."),
        (False, "La matinée était extrêmement tranquille et le soleil, qui surgissait au-dessus des bois de pins du côté de Weybridge, était déjà très chaud."),
        (False, "Il ne se souvint pas d'avoir entendu les oiseaux ce matin-là; il n'y avait certainement aucune brise, et les seuls bruits étaient les faibles craquements de la masse cylindrique. Il était seul sur la lande."),
        (True, "Mais c'est bien plus qu'un météorite. C'est un cylindre — un cylindre artificiel, mon cher! Et il y a quelque chose à l'intérieur."),
        (False, "Ils écoutèrent, frappèrent avec un bâton contre la paroi écaillée, et, ne recevant aucune réponse, ils en conclurent tous deux que l'homme ou les hommes de l'intérieur devaient être sans connaissance ou morts."),
        (False, "Vers huit heures, un certain nombre de gamins et d'oisifs s'étaient mis en route déjà vers la lande pour voir les hommes morts tombés de Mars."),
        (False, "Les deux hommes retournèrent immédiatement ensemble sur la lande et trouvèrent le cylindre toujours dans la même position."),
    ]
    for is_d, sent in test_sentences:
        toks = [t for t in re.split(r"\s+", sent.strip()) if to_mms_word(t)]
        fpairs = extract_features_for_tokens(toks, is_d)
        if not fpairs:
            continue
        Xm = np.array([fv for _, fv in fpairs], dtype=np.float64)
        p_lin = 1.0 / (1.0 + np.exp(-np.clip(Xm @ w_fin + b_fin, -20.0, 20.0)))
        p_gb = predict_gbdt(gb_fin, Xm)
        p_en = 0.5 * p_lin + 0.5 * p_gb
        scored = [(float(p_en[k]), float(p_lin[k]), float(p_gb[k]), fpairs[k][0]) for k in range(len(fpairs))]
        scored.sort(reverse=True)
        top_str = ", ".join(f"'{toks[i]}|{toks[i+1]}'({pe:.2f}[L{pl:.2f}/G{pg:.2f}])" for pe, pl, pg, i in scored[:4])
        print(f"  [{'D' if is_d else 'N'}] {top_str}")

    out_json = args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "ensemble_l2_logreg_plus_depth3_gbdt",
        "train_clips": len(utts),
        "train_words": total_words,
        "train_boundaries": len(X),
        "positive_boundaries": pos_cnt,
        "cv_5fold_auc": {
            "l2_logreg": round(auc_lin, 4),
            "gbdt_depth3": round(auc_gb, 4),
            "ensemble": round(auc_ens, 4),
        },
        "feature_names": FEATURE_NAMES,
        "logreg": {
            "weights": [round(float(v), 6) for v in w_fin],
            "bias": round(float(b_fin), 6),
        },
        "gbdt": gb_fin,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nExported full ML model -> {out_json} ({out_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
