"""Read the pooled text dataset written by mer.data.build_text, and sample it
in a class-balanced way while training.

load_pooled returns the same columns as mer.data.meld.load_split (plus source,
lang, weak, context_only), so the text model can use it without other changes.
Rows that are not part of a dialogue get their own dialogue_id, so they never
receive context from other rows. Rows with context_only=True are only there to
give earlier turns as context and must be dropped after add_context
(drop_context_rows).

balanced_weights gives every train row a sampling weight so that, in
expectation, each language gets a share of the batches (language_power: 0 =
all languages equal, 1 = in proportion to their size) and inside a language
every emotion is equally likely (class_power 1 = equal, 0 = natural shares).
Rows are drawn with replacement, so rare rows (e.g. disgust) are seen more
often and frequent rows (joy, neutral) are spread over the epochs. Nothing is
generated and the files are not changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mer.data.meld import LABEL2ID

MELD_COLUMNS = ["dialogue_id", "utterance_id", "speaker", "utterance", "emotion", "sentiment", "label"]


def load_pooled(pooled_dir: str | Path, split: str = "train", sources: list[str] | None = None,
                include_weak: bool = True, include_projected: bool = True,
                file: str | None = None, exclude_sources: list[str] | None = None) -> pd.DataFrame:
    """file: parquet file name inside pooled_dir (default <split>.parquet; use
    train_full.parquet for the whole unbalanced pool). exclude_sources: drop
    these sources (names that are not in the file are ignored), e.g.
    ["kk_annotated"] for a model that has never seen Kazakh."""
    df = pd.read_parquet(Path(pooled_dir) / (file or f"{split}.parquet"))
    if sources:
        unknown = set(sources) - set(df["source"].unique())
        if unknown:
            raise ValueError(f"Sources not in {file or split}: {sorted(unknown)}")
        df = df[df["source"].isin(sources)]
    if exclude_sources:
        df = df[~df["source"].isin(exclude_sources)]
    if not include_weak:
        df = df[~df["weak"]]
    if not include_projected and "projected" in df:
        df = df[~df["projected"]]
    if "context_only" not in df:
        df["context_only"] = False
    if "projected" not in df:
        df["projected"] = False
    df = df.reset_index(drop=True)
    alone = df["dialogue_id"].isna()
    df["dialogue_id"] = df["dialogue_id"].astype(object)
    df.loc[alone, "dialogue_id"] = (df.loc[alone, "source"] + ":" + split + ":"
                                    + df.index[alone].astype(str))
    df["utterance_id"] = pd.to_numeric(df["utterance_id"], errors="coerce").fillna(0).astype(int)
    df["speaker"] = df["speaker"].fillna("").astype(str)
    df["utterance"] = df["text"]
    df["sentiment"] = None
    df["label"] = df["emotion"].map(LABEL2ID).astype(int)
    # Turn order inside each dialogue, so add_context sees the previous turns.
    df = df.sort_values(["dialogue_id", "utterance_id"], kind="stable").reset_index(drop=True)
    return df[MELD_COLUMNS + ["source", "lang", "weak", "projected", "context_only"]]


def drop_context_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Call after add_context: remove rows that were kept only as context."""
    if "context_only" not in df:
        return df
    return df[~df["context_only"].astype(bool)].reset_index(drop=True)


def balanced_weights(df: pd.DataFrame, class_power: float = 1.0, language_power: float = 0.5,
                     weak_weight: float = 1.0) -> np.ndarray:
    """Sampling weight per row (sums to 1). See module doc."""
    lang = df["lang"].fillna("en").to_numpy()
    label = df["label"].to_numpy()
    n_lang = pd.Series(lang).value_counts()
    lang_share = n_lang.astype(float) ** language_power
    lang_share /= lang_share.sum()

    w = np.zeros(len(df), dtype=np.float64)
    for lg, share in lang_share.items():
        in_lang = lang == lg
        counts = pd.Series(label[in_lang]).value_counts()
        class_share = counts.astype(float) ** (1.0 - class_power)
        class_share /= class_share.sum()
        # each row of class c in language lg: share(lg) * share(c | lg) / count(c, lg)
        per_row = (class_share / counts) * share
        w[in_lang] = pd.Series(label[in_lang]).map(per_row).to_numpy()
    if weak_weight != 1.0 and "weak" in df:
        w = np.where(df["weak"].to_numpy(dtype=bool), w * weak_weight, w)
    return w / w.sum()


def expected_mix(df: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Expected share of each (language, emotion) in the sampled batches, in %."""
    t = (pd.DataFrame({"lang": df["lang"].fillna("en"), "emotion": df["emotion"], "w": weights})
         .pivot_table(index="lang", columns="emotion", values="w", aggfunc="sum", fill_value=0))
    return (t * 100).round(2)
