"""Turn the hand-labelled Kazakh sheet into the kk_annotated CSV used by build_text.

Input: the labelling workbook (kk_labeling_pool_3000.xlsx, sheet "label") or
the same table as CSV, with columns id, text, annotator_1, annotator_2,
"emotion (agreed)" (or "emotion"). Rows nobody has labelled yet are ignored,
so the script can be run after every batch.

Final label of a row:
- the agreed emotion, if it is filled in;
- otherwise the common label, if both annotators gave the same one;
- otherwise, if only one annotator labelled it, that label (single=True);
  these can be left out with --two_annotators_only;
- rows where the annotators disagree and no agreed label is given are left
  out and listed in the report, so they can be discussed;
- rows that an annotator marked "unclear" are left out.

Split: fixed by the row id (hash), about 80/10/10, so a row never changes split
when more batches are added.

Usage:
    python -m mer.data.kk_from_sheet --sheet kk_labeling_pool_3000.xlsx \
        --out data/own/kk_labeled.csv [--meta kk_labeling_pool_meta.csv]
    python -m mer.data.kk_from_sheet --sheet ... --reorder kk_labeling_pool_next.xlsx \
        --meta kk_labeling_pool_meta.csv

--reorder writes a copy of the workbook in which every row that already has a
label stays where it is, and the unlabelled rows are put in batches of
--batch rows that start with texts containing cue words for the rare emotions
(fear, disgust, surprise, sadness, anger), so the rare classes grow first. The
cue bucket itself is not shown to the annotators.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from mer.data.meld import EMOTIONS

ALIASES = {
    "happy": "joy", "happiness": "joy", "angry": "anger", "sad": "sadness",
    "scared": "fear", "fearful": "fear", "afraid": "fear", "disgusted": "disgust",
    "surprised": "surprise", "neutrality": "neutral", "none": "neutral",
}
RARE_FIRST = ["fear", "disgust", "surprise", "sadness", "anger"]
SKIP = {"unclear", "skip", "other", "?", "mixed"}  # annotator could not decide


def norm_label(value) -> str | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    v = str(value).strip().lower()
    v = ALIASES.get(v, v)
    if v in SKIP:
        return "unclear"
    return v if v in EMOTIONS else "invalid:" + v


def stable_split(row_id: str) -> str:
    h = int(hashlib.md5(str(row_id).encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "dev" if h == 1 else "train"


def read_sheet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path, sheet_name="label") if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
    agreed = next((c for c in df.columns if str(c).startswith("emotion")), None)
    df["a1"] = df["annotator_1"].map(norm_label)
    df["a2"] = df["annotator_2"].map(norm_label)
    df["agreed"] = df[agreed].map(norm_label) if agreed else None
    return df


def resolve(df: pd.DataFrame) -> pd.DataFrame:
    def pick(r):
        agreed, a1, a2 = (r[c] if pd.notna(r[c]) else None for c in ["agreed", "a1", "a2"])
        if agreed:
            return (None, "unclear") if agreed == "unclear" else (agreed, "agreed")
        if "unclear" in (a1, a2):
            return None, "unclear"
        if a1 and a2:
            return (a1, "both") if a1 == a2 else (None, "disagree")
        if a1 or a2:
            return a1 or a2, "single"
        return None, "unlabelled"
    out = df.copy()
    out[["emotion", "status"]] = out.apply(lambda r: pd.Series(pick(r)), axis=1)
    bad = out["emotion"].fillna("").str.startswith("invalid:")
    out.loc[bad, "status"] = "invalid_label"
    out.loc[bad, "emotion"] = None
    return out


def cohen_kappa(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) == 0:
        return None
    po = (a == b).mean()
    pe = sum((a == e).mean() * (b == e).mean() for e in EMOTIONS)
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else None


def report(res: pd.DataFrame, meta: pd.DataFrame | None) -> str:
    lab = res[res["emotion"].notna()]
    both = res[res["a1"].notna() & res["a2"].notna()
               & res["a1"].isin(EMOTIONS) & res["a2"].isin(EMOTIONS)]
    counts = lab["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
    lines = ["# Kazakh labels", "",
             f"Rows in sheet: {len(res)}; labelled and usable: {len(lab)}.", "",
             "Status: " + ", ".join(f"{k} {v}" for k, v in res["status"].value_counts().items()), ""]
    if len(both):
        lines += [f"Both annotators labelled {len(both)} rows: raw agreement "
                  f"{(both['a1'] == both['a2']).mean():.1%}, Cohen's kappa {cohen_kappa(both['a1'], both['a2'])}.", ""]
    rare = max(counts.min(), 1)
    lines += ["## Usable rows per class", "",
              pd.crosstab(lab["emotion"], lab["split"]).reindex(index=EMOTIONS, fill_value=0)
              .reindex(columns=["train", "dev", "test"], fill_value=0).assign(total=counts).to_markdown(), "",
              f"Largest / rarest class: {counts.max()} / {counts.min()} = {counts.max() / rare:.1f}x "
              f"(1.0 would be perfectly balanced).", ""]
    if meta is not None:
        m = lab.merge(meta[["id", "bucket"]], on="id", how="left")
        lines += ["## Cue bucket vs label (how often a cue word meant that emotion)", "",
                  pd.crosstab(m["bucket"], m["emotion"]).reindex(columns=EMOTIONS, fill_value=0).to_markdown(), ""]
    dis = res[res["status"] == "disagree"]
    if len(dis):
        lines += ["## Disagreements to discuss", "", dis[["id", "a1", "a2", "text"]].to_markdown(index=False), ""]
    return "\n".join(lines)


def reorder(sheet_path: Path, res: pd.DataFrame, meta: pd.DataFrame, out: Path, batch: int, seed: int):
    """Write a copy of the workbook: labelled rows first (unchanged order), then
    unlabelled rows in batches that start with the rare-emotion cue texts."""
    raw = pd.read_excel(sheet_path, sheet_name=None)
    sheet = raw["label"]
    done = res["status"] != "unlabelled"
    todo = res.loc[~done, ["id"]].merge(meta[["id", "bucket"]], on="id", how="left")
    todo = todo.sample(frac=1.0, random_state=seed)
    cue = todo[todo["bucket"].isin(RARE_FIRST)]
    rest = todo[~todo["bucket"].isin(RARE_FIRST)]
    # Round-robin over the cue buckets so every batch has all rare emotions.
    cue = cue.assign(_k=cue.groupby("bucket").cumcount()).sort_values(
        ["_k", "bucket"], key=lambda s: s if s.name == "_k" else s.map(RARE_FIRST.index))
    # Each batch: about 70 % cue texts, 30 % others, until the cue texts run out.
    n_cue = int(batch * 0.7)
    order, ci, ri = [], 0, 0
    while ci < len(cue) or ri < len(rest):
        take_c = cue["id"].iloc[ci:ci + n_cue].tolist()
        ci += len(take_c)
        take_r = rest["id"].iloc[ri:ri + batch - len(take_c)].tolist()
        ri += len(take_r)
        part = pd.Series(take_c + take_r).sample(frac=1.0, random_state=seed + ci).tolist()
        order += part
    ids = sheet.loc[done.values, "id"].tolist() + order
    new = sheet.set_index("id").loc[ids].reset_index()
    first = int(done.sum())
    new.insert(1, "batch", [0] * first + [1 + i // batch for i in range(len(new) - first)])
    with pd.ExcelWriter(out) as xw:
        new.to_excel(xw, sheet_name="label", index=False)
        for name, frame in raw.items():
            if name != "label":
                frame.to_excel(xw, sheet_name=name, index=False)
    return new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", required=True)
    parser.add_argument("--out", default="data/own/kk_labeled.csv")
    parser.add_argument("--meta", default=None, help="pool_meta.csv (cue buckets) for the report")
    parser.add_argument("--two_annotators_only", action="store_true")
    parser.add_argument("--reorder", default=None, help="write a reordered copy of the workbook here")
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = resolve(read_sheet(args.sheet))
    res["split"] = res["id"].map(stable_split)
    if args.two_annotators_only:
        res.loc[res["status"] == "single", "emotion"] = None
    meta = pd.read_csv(args.meta) if args.meta else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lab = res[res["emotion"].notna()]
    lab[["id", "text", "emotion", "split", "status"]].to_csv(out, index=False)
    rep = report(res, meta)
    out.with_suffix(".report.md").write_text(rep)
    print(rep)
    print(f"{len(lab)} labelled rows -> {out}")
    if args.reorder:
        if meta is None:
            raise SystemExit("--reorder needs --meta")
        reorder(Path(args.sheet), res, meta, Path(args.reorder), args.batch, args.seed)
        print(f"reordered workbook -> {args.reorder}")


if __name__ == "__main__":
    main()
