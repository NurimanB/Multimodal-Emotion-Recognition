"""Kazakh evaluation: score text emotion models on our Kazakh texts and compare
them with their English and Russian scores.

The question it answers: how much is lost when a model trained on English (and
Russian) is used on Kazakh it never saw (zero-shot transfer)? For each model it
reports weighted/macro F1 on

  - our Kazakh set: Google Form texts (kk_form_labeled.csv, label = writer's own
    choice) and/or the hand-labelled reviews (kk_labeled.csv), shown together
    and separately, because elicited and natural texts are not the same thing;
  - the pooled test set per language (en, ru), with the same checkpoint.

Splitting by respondent: one person writes up to 7 texts, and these are not
independent (same style, same words). So
  - the confidence intervals are a cluster bootstrap: whole respondents are
    resampled, not single texts;
  - the train/dev/test split is by respondent (form) or by row id (reviews),
    the same hash rule as form_to_dataset.py and mer.data.kk_from_sheet, so a
    respondent never appears in two splits;
  - --write_folds gives k respondent-grouped folds for later few-shot runs.

Zero-shot check: if a model's run config shows it was trained on the pooled set
with Kazakh rows (kk_annotated), every Kazakh text it saw is removed from the
evaluation of ALL models (so they are scored on the same rows) and the model is
marked saw_kk=True in the table.

Usage (GPU or CPU; predictions are cached, so the second run only recomputes
the metrics):

    python -m mer.evaluation.kk_eval \
        --kk data/own/kk_form_labeled.csv data/own/kk_labeled.csv \
        --model xlmr_meld=outputs/text_xlmr_large_save \
        --model xlmr_pooled_nokk=outputs/text_xlmr_large_pooled_nokk \
        --pooled_dir data/text_v2 --out outputs/kk_eval

A model path is a run folder (output_dir of mer.text.train with save_model=true,
holding config.json and best_model/) or a checkpoint folder. The first model is
the reference for the paired differences.

Outputs in --out: comparison.md (main table), results.json (everything),
kk_rows.csv (the evaluated Kazakh rows with group and split), and per model
<name>/kk_predictions.csv, <name>/pooled_predictions.csv, <name>/kk_confusion.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from mer.data.meld import EMOTIONS, LABEL2ID

PROB_COLS = [f"p_{e}" for e in EMOTIONS]


# ---------------------------------------------------------------- Kazakh rows

def norm_text(text) -> str:
    """Lower case, letters and digits only (to find the same text twice)."""
    t = str(text).lower().replace("ё", "е")
    t = re.sub(r"[^\w\s]|_", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def stable_split(key: str) -> str:
    """Same rule as form_to_dataset.py and mer.data.kk_from_sheet (about 80/10/10)."""
    h = int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "dev" if h == 1 else "train"


def group_of(row_id: str) -> str:
    """Respondent for form rows (kf_<respondent>_<n>), the row itself otherwise."""
    m = re.match(r"^kf_([0-9a-f]+)_\d+$", str(row_id))
    return f"resp:{m.group(1)}" if m else f"row:{row_id}"


def load_kk(paths: list[str | Path]) -> pd.DataFrame:
    """Read kk_labeled.csv-style files (id, text, emotion[, split, status]).

    Adds kind (form / reviews), group (respondent or row) and split (by group).
    Unknown labels, empty texts and repeated texts are dropped (first file wins).
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype=str)
        missing = {"id", "text", "emotion"} - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        df = df.assign(file=Path(path).name)
        frames.append(df[["id", "text", "emotion", "file"]])
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].fillna("").str.strip()
    df["emotion"] = df["emotion"].fillna("").str.strip().str.lower()
    df = df[(df["text"] != "") & df["emotion"].isin(EMOTIONS)]
    df["norm"] = df["text"].map(norm_text)
    df = df.drop_duplicates("norm").drop_duplicates("id")
    df["group"] = df["id"].map(group_of)
    df["kind"] = np.where(df["group"].str.startswith("resp:"), "form", "reviews")
    # Respondent rows: hash of the respondent (as form_to_dataset.py); other rows: hash of the id.
    df["split"] = [stable_split(g.split(":", 1)[1]) for g in df["group"]]
    df["label"] = df["emotion"].map(LABEL2ID).astype(int)
    return df.reset_index(drop=True)


def respondent_folds(df: pd.DataFrame, k: int = 5) -> pd.Series:
    """Fold number per row, all texts of one respondent in the same fold.

    Greedy: biggest groups first, each into the fold with fewest rows, so folds
    are close in size; stable for the same data.
    """
    sizes = df.groupby("group").size().sort_values(ascending=False, kind="stable")
    fill = [0] * k
    fold_of = {}
    for g, n in sizes.items():
        f = int(np.argmin(fill))
        fold_of[g] = f
        fill[f] += n
    return df["group"].map(fold_of)


# ------------------------------------------------------------- what was seen

def run_config(model_path: str | Path) -> tuple[Path, Path | None, dict]:
    """(checkpoint dir, config.json or None, config dict) for a run or checkpoint folder."""
    p = Path(model_path)
    ckpt = p / "best_model" if (p / "best_model").is_dir() else p
    for cand in [p / "config.json", ckpt.parent / "config.json"]:
        if cand.is_file():
            cfg = json.loads(cand.read_text(encoding="utf-8"))
            if "dataset" in cfg or "model_name" in cfg:  # run config, not the HF model config
                return ckpt, cand, cfg
    return ckpt, None, {}


def kk_seen_in_training(cfg: dict, pooled_dir: str | Path | None = None) -> tuple[bool | None, set]:
    """(saw_kk, normalised Kazakh texts it trained on). saw_kk None = cannot tell."""
    if not cfg:
        return None, set()
    if cfg.get("dataset", "meld") != "pooled":
        return False, set()
    sources = cfg.get("train_sources")
    if sources is not None and "kk_annotated" not in sources:
        return False, set()
    if "kk_annotated" in (cfg.get("exclude_sources") or []):
        return False, set()
    path = Path(pooled_dir or cfg.get("pooled_dir", "data/text_v2")) / (cfg.get("pooled_file") or "train.parquet")
    if not path.is_file():
        print(f"warning: {path} not found, cannot check which Kazakh texts the model saw")
        return None, set()
    train = pd.read_parquet(path, columns=["text", "lang", "source"])
    kk = train.loc[(train["lang"] == "kk") & ~train["source"].isin(cfg.get("exclude_sources") or []), "text"]
    return len(kk) > 0, set(kk.map(norm_text))


# --------------------------------------------------------------- predictions

def predict_rows(predictor, df: pd.DataFrame, batch_size: int = 32) -> tuple[pd.DataFrame, np.ndarray]:
    """(rows that were scored, N x 7 probabilities) for rows with dialogue_id,
    utterance_id, speaker, utterance, in the model's own input format."""
    from mer.data.meld import add_context
    from mer.data.pooled import drop_context_rows
    from mer.text.encoding import encode_example

    cfg = predictor.cfg
    prepared = add_context(df, int(cfg.get("n_context", 3)), cfg.get("with_speaker", True),
                           sep=f" {predictor.tokenizer.sep_token} ", n_future=int(cfg.get("n_future", 0)))
    prepared = drop_context_rows(prepared)
    out = []
    for start in range(0, len(prepared), batch_size):
        chunk = prepared.iloc[start:start + batch_size]
        feats = [encode_example(predictor.tokenizer, r.target, r.context, int(cfg.get("max_length", 256)))
                 for r in chunk.itertuples()]
        out.append(predictor._forward(feats))
    return prepared, np.concatenate(out) if out else np.zeros((0, len(EMOTIONS)))


def kk_frame(kk: pd.DataFrame) -> pd.DataFrame:
    """Kazakh rows as stand-alone utterances (no context, no speaker)."""
    return pd.DataFrame({"dialogue_id": "kk:" + kk["id"], "utterance_id": 0, "speaker": "",
                         "utterance": kk["text"], "emotion": kk["emotion"], "sentiment": None,
                         "label": kk["label"], "context_only": False, "id": kk["id"]})


def pooled_test(pooled_dir: str | Path, langs=("en", "ru"), limit_per_lang: int | None = None,
                seed: int = 0) -> pd.DataFrame:
    from mer.data.pooled import load_pooled

    df = load_pooled(pooled_dir, "test", include_weak=True)
    df = df[df["lang"].isin(langs)]
    if limit_per_lang:
        # Keep whole dialogues so the context stays right; sample dialogues per language.
        keep = []
        for _, g in df.groupby("lang"):
            dialogues = g["dialogue_id"].drop_duplicates().sample(frac=1, random_state=seed)
            sizes = g.groupby("dialogue_id").size().reindex(dialogues)
            keep += list(dialogues[(sizes.cumsum() <= limit_per_lang).to_numpy()])
        df = df[df["dialogue_id"].isin(keep)]
    return df.reset_index(drop=True)


def with_probs(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out[PROB_COLS] = probs
    out["pred"] = probs.argmax(axis=1)
    return out


# -------------------------------------------------------------------- metrics

def scores(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    labels = list(range(len(EMOTIONS)))
    per = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    support = np.bincount(y, minlength=len(EMOTIONS))
    return {"n": int(len(y)),
            "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y, pred, labels=[l for l in labels if support[l] > 0],
                                       average="macro", zero_division=0)) if len(y) else 0.0,
            "accuracy": float(accuracy_score(y, pred)) if len(y) else 0.0,
            "per_class_f1": {e: round(float(f), 4) for e, f in zip(EMOTIONS, per)},
            "support": {e: int(s) for e, s in zip(EMOTIONS, support)},
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist()}


def _group_index(groups) -> list[np.ndarray]:
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(uniq)))[:-1]
    return np.split(order, bounds)


def cluster_bootstrap(y, preds: dict[str, np.ndarray], groups, n_boot: int = 1000, seed: int = 0,
                      reference: str | None = None, metric: str = "weighted") -> dict:
    """95% intervals by resampling whole groups (respondents) with replacement.

    For every model: interval of its F1. For every model except the reference:
    interval of (model - reference) on the same resamples, and the share of
    resamples where the model is not better (a one-sided bootstrap p-value).
    """
    y = np.asarray(y)
    idx = _group_index(groups)
    rng = np.random.default_rng(seed)
    labels = list(range(len(EMOTIONS)))
    vals = {m: np.empty(n_boot) for m in preds}
    for b in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        for m, p in preds.items():
            vals[m][b] = f1_score(y[pick], np.asarray(p)[pick], labels=labels, average=metric, zero_division=0)
    out = {m: {"ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]}
           for m, v in vals.items()}
    if reference in vals:
        for m, v in vals.items():
            if m == reference:
                continue
            d = v - vals[reference]
            out[m]["diff_vs_reference"] = {
                "reference": reference, "mean": round(float(d.mean()), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                "p_not_better": round(float((d <= 0).mean()), 4)}
    out["_n_groups"] = len(idx)
    return out


def majority_floor(y) -> dict:
    """Score of always predicting the most frequent Kazakh class (a floor, not a model)."""
    y = np.asarray(y)
    return scores(y, np.full(len(y), np.bincount(y, minlength=len(EMOTIONS)).argmax()))


# --------------------------------------------------------------------- report

def fmt(v, digits=3):
    return "–" if v is None else f"{v:.{digits}f}"


def comparison_table(results: dict) -> str:
    head = ("| model | saw KK in training | EN wF1 | RU wF1 | KK wF1 [95% CI] | KK macro F1 "
            "| KK form wF1 | KK reviews wF1 | KK − EN | KK − RU |")
    lines = [head, "|" + "---|" * 10]
    for name, r in results["models"].items():
        kk = r["kk"]["all"]
        en = r.get("pooled", {}).get("en", {}).get("weighted_f1")
        ru = r.get("pooled", {}).get("ru", {}).get("weighted_f1")
        ci = r["kk"].get("bootstrap", {}).get("ci95")
        cell = fmt(kk["weighted_f1"]) + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
        form = r["kk"].get("form", {}).get("weighted_f1")
        rev = r["kk"].get("reviews", {}).get("weighted_f1")
        lines.append(f"| {name} | {r['saw_kk']} | {fmt(en)} | {fmt(ru)} | {cell} | {fmt(kk['macro_f1'])} "
                     f"| {fmt(form)} | {fmt(rev)} | {fmt(None if en is None else kk['weighted_f1'] - en, 3)} "
                     f"| {fmt(None if ru is None else kk['weighted_f1'] - ru, 3)} |")
    floor = results["majority_floor"]
    lines.append(f"| majority class (floor) | – | – | – | {fmt(floor['weighted_f1'])} | "
                 f"{fmt(floor['macro_f1'])} | – | – | – | – |")
    return "\n".join(lines)


def write_report(out: Path, results: dict) -> str:
    kk = results["kk_set"]
    lines = ["# Kazakh evaluation", "",
             f"Kazakh rows evaluated: {kk['n_rows']} ({kk['n_form']} form, {kk['n_reviews']} reviews) "
             f"from {kk['n_groups']} groups ({kk['n_respondents']} respondents). Split used: {kk['split']}. "
             f"Removed because a model trained on them: {kk['removed_seen']}.", "",
             "Weighted F1. KK = our Kazakh set; EN/RU = pooled test set of the same language with the "
             "same checkpoint. 95% CI = cluster bootstrap over respondents "
             f"({results['n_boot']} resamples).", "",
             comparison_table(results), ""]
    ref = results.get("reference")
    diffs = [(m, r["kk"]["bootstrap"].get("diff_vs_reference")) for m, r in results["models"].items()]
    diffs = [(m, d) for m, d in diffs if d]
    if diffs:
        lines += [f"## Kazakh wF1 difference vs {ref} (paired, same resamples)", "",
                  "| model | mean diff | 95% CI | share of resamples not better |", "|---|---|---|---|"]
        lines += [f"| {m} | {d['mean']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['p_not_better']:.3f} |"
                  for m, d in diffs]
        lines.append("")
    lines += ["## Kazakh F1 per class", "",
              "| model | " + " | ".join(EMOTIONS) + " |", "|" + "---|" * (len(EMOTIONS) + 1)]
    for m, r in results["models"].items():
        pc = r["kk"]["all"]["per_class_f1"]
        lines.append(f"| {m} | " + " | ".join(f"{pc[e]:.2f}" for e in EMOTIONS) + " |")
    sup = kk["support"]
    lines.append("| support | " + " | ".join(str(sup[e]) for e in EMOTIONS) + " |")
    small = [e for e in EMOTIONS if sup[e] < 20]
    if small:
        lines += ["", f"Fewer than 20 Kazakh examples: {', '.join(small)}; their F1 is very noisy."]
    text = "\n".join(lines) + "\n"
    (out / "comparison.md").write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------- main

def parse_models(items: list[str]) -> dict[str, str]:
    models = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--model must be NAME=PATH, got {item!r}")
        if name in models:
            raise SystemExit(f"model name used twice: {name}")
        models[name] = path
    return models


def evaluate(kk: pd.DataFrame, model_preds: dict, saw: dict, n_boot: int, seed: int) -> dict:
    """model_preds: name -> {"kk": DataFrame with id, pred; "pooled": DataFrame with lang, label, pred or None}."""
    names = list(model_preds)
    results = {"reference": names[0] if names else None, "n_boot": n_boot, "models": {}}
    y = kk["label"].to_numpy()
    aligned = {}
    for m in names:
        p = model_preds[m]["kk"].set_index("id")["pred"]
        missing = set(kk["id"]) - set(p.index)
        if missing:
            raise ValueError(f"{m}: no prediction for {len(missing)} Kazakh rows (stale cache? use --refresh)")
        aligned[m] = p.reindex(kk["id"]).to_numpy().astype(int)
    boot = cluster_bootstrap(y, aligned, kk["group"], n_boot, seed, reference=results["reference"]) if names else {}
    for m in names:
        r = {"saw_kk": saw[m], "kk": {"all": scores(y, aligned[m]), "bootstrap": boot.get(m, {})}}
        for kind, g in kk.groupby("kind"):
            r["kk"][kind] = scores(g["label"], aligned[m][g.index])
        pooled = model_preds[m].get("pooled")
        if pooled is not None and len(pooled):
            r["pooled"] = {lang: scores(g["label"], g["pred"]) for lang, g in pooled.groupby("lang")}
            r["pooled_by_source"] = {s: {k: v for k, v in scores(g["label"], g["pred"]).items()
                                         if k in ("n", "weighted_f1", "macro_f1")}
                                     for s, g in pooled.groupby("source")}
        results["models"][m] = r
    results["majority_floor"] = majority_floor(y)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kk", nargs="+", required=True, help="kk_form_labeled.csv and/or kk_labeled.csv")
    ap.add_argument("--model", action="append", default=[], help="NAME=PATH (run or checkpoint folder)")
    ap.add_argument("--out", default="outputs/kk_eval")
    ap.add_argument("--pooled_dir", default=None, help="pooled set for EN/RU scores and the seen-text check")
    ap.add_argument("--split", choices=["all", "test", "dev+test"], default="all",
                    help="all = every Kazakh row (zero-shot); test = respondent-split test only")
    ap.add_argument("--kinds", nargs="+", choices=["form", "reviews"], default=["form", "reviews"])
    ap.add_argument("--limit_pooled", type=int, default=None, help="max EN/RU pooled test rows per language")
    ap.add_argument("--no_pooled", action="store_true", help="skip the EN/RU pooled test")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--refresh", action="store_true", help="predict again even if cached predictions exist")
    ap.add_argument("--write_folds", type=int, default=0, help="also write kk_folds.csv with k respondent folds")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kk = load_kk(args.kk)
    kk = kk[kk["kind"].isin(args.kinds)]
    if args.split != "all":
        kk = kk[kk["split"].isin(args.split.split("+"))]
    models = parse_models(args.model)

    saw, seen_all = {}, set()
    for name, path in models.items():
        _, _, cfg = run_config(path)
        saw[name], seen = kk_seen_in_training(cfg, args.pooled_dir)
        seen_all |= seen
    before = len(kk)
    kk = kk[~kk["norm"].isin(seen_all)].reset_index(drop=True)
    removed = before - len(kk)
    if kk.empty:
        raise SystemExit("No Kazakh rows left to evaluate.")
    if args.write_folds:
        kk.assign(fold=respondent_folds(kk, args.write_folds))[["id", "group", "kind", "emotion", "fold"]].to_csv(
            out / "kk_folds.csv", index=False)
    kk[["id", "text", "emotion", "kind", "group", "split", "file"]].to_csv(out / "kk_rows.csv", index=False)

    pooled = None
    if models and args.pooled_dir and not args.no_pooled:
        pooled = pooled_test(args.pooled_dir, limit_per_lang=args.limit_pooled, seed=args.seed)

    model_preds = {}
    for name, path in models.items():
        mdir = out / name
        mdir.mkdir(exist_ok=True)
        kk_cache, pooled_cache = mdir / "kk_predictions.csv", mdir / "pooled_predictions.csv"
        cached_kk = pd.read_csv(kk_cache, dtype={"id": str}) if kk_cache.exists() and not args.refresh else None
        need_kk = cached_kk is None or not set(kk["id"]) <= set(cached_kk["id"])
        need_pooled = pooled is not None and (args.refresh or not pooled_cache.exists())
        predictor = None
        if need_kk or need_pooled:
            from mer.evaluation.inference import Predictor
            ckpt, cfg_path, _ = run_config(path)
            print(f"[{name}] loading {ckpt}")
            predictor = Predictor(ckpt, str(cfg_path) if cfg_path else None, device=args.device)
        if need_kk:
            frame, probs = predict_rows(predictor, kk_frame(kk), args.batch_size)
            cached_kk = with_probs(frame[["id", "label"]], probs)
            cached_kk.to_csv(kk_cache, index=False)
        pooled_pred = None
        if pooled is not None:
            if need_pooled:
                frame, probs = predict_rows(predictor, pooled, args.batch_size)
                pooled_pred = with_probs(frame[["dialogue_id", "utterance_id", "lang", "source", "label"]], probs)
                pooled_pred.to_csv(pooled_cache, index=False)
            else:
                pooled_pred = pd.read_csv(pooled_cache)
        elif pooled_cache.exists() and not args.no_pooled:
            pooled_pred = pd.read_csv(pooled_cache)
        model_preds[name] = {"kk": cached_kk, "pooled": pooled_pred}
        del predictor

    results = evaluate(kk, model_preds, saw, args.n_boot, args.seed)
    sup = kk["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
    results["kk_set"] = {"files": args.kk, "split": args.split, "n_rows": len(kk),
                         "n_form": int((kk["kind"] == "form").sum()), "n_reviews": int((kk["kind"] == "reviews").sum()),
                         "n_groups": int(kk["group"].nunique()),
                         "n_respondents": int(kk.loc[kk["kind"] == "form", "group"].nunique()),
                         "removed_seen": removed, "support": {e: int(v) for e, v in sup.items()}}
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if models:
        try:
            from mer.evaluation.report import plot_confusion
            for name, r in results["models"].items():
                plot_confusion(r["kk"]["all"]["confusion_matrix"], out / name / "kk_confusion.png",
                               f"{name}: Kazakh (n={len(kk)})", normalized=True)
        except ImportError:
            print("matplotlib not installed: no confusion plots")
        print(write_report(out, results))
    else:
        print(f"No --model given: wrote {out / 'kk_rows.csv'} only "
              f"({len(kk)} rows, {results['kk_set']['n_groups']} groups).")


if __name__ == "__main__":
    main()
