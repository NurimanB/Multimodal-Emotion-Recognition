import numpy as np
import pandas as pd

from mer.data.build_text import balance_report, balance_train
from mer.data.kk_from_sheet import resolve, stable_split
from mer.data.text_sources import COLUMNS


def frame(**cols):
    df = pd.DataFrame(cols)
    for col in COLUMNS:
        if col not in df:
            df[col] = None
    df["weak"] = df["weak"].fillna(False).astype(bool)
    df["projected"] = df["projected"].fillna(False).astype(bool)
    df["split"] = "train"
    return df


def test_caps_keep_meld_and_prefer_human_labels():
    emo = ["joy"] * 50 + ["fear"] * 10
    src = ["meld"] * 5 + ["carer"] * 30 + ["goemotions"] * 15 + ["goemotions"] * 10
    df = frame(text=[f"t{i}" for i in range(60)], emotion=emo, source=src, lang="en",
               weak=[s == "carer" for s in src])
    out = balance_train(df, max_ratio=2.0, min_cap=0, context_turns=0, seed=0)
    joy = out[out["emotion"] == "joy"]
    assert len(joy) == 20 and len(out[out["emotion"] == "fear"]) == 10
    assert (joy["source"] == "meld").sum() == 5
    assert (joy["source"] == "goemotions").sum() == 15  # human before weak
    assert not out["context_only"].any()


def test_min_cap_and_per_language():
    df = frame(text=[f"t{i}" for i in range(40)], emotion=["joy"] * 30 + ["fear"] * 10,
               source="x", lang=["en"] * 20 + ["ru"] * 20)
    out = balance_train(df, max_ratio=1.0, min_cap=0, context_turns=0, seed=0)
    counts = pd.crosstab(out["lang"], out["emotion"])
    assert counts.loc["en", "joy"] == 20 and counts.loc["en"].get("fear", 0) == 0
    assert counts.loc["ru", "joy"] == 10 and counts.loc["ru", "fear"] == 10
    out = balance_train(df, max_ratio=1.0, min_cap=25, context_turns=0, seed=0)
    assert len(out) == 40  # min_cap protects small languages


def test_context_rows_are_kept_but_marked():
    n = 6
    df = frame(text=[f"t{i}" for i in range(n)], emotion=["joy"] * 5 + ["fear"],
               source="emorynlp", lang="en", dialogue_id="d1", utterance_id=list(range(n)))
    out = balance_train(df, max_ratio=1.0, min_cap=0, context_turns=2, seed=0)
    assert (~out["context_only"]).sum() == 2
    kept = out[~out["context_only"]]
    for uid in kept["utterance_id"]:
        for k in (1, 2):
            if uid - k >= 0:
                assert uid - k in set(out["utterance_id"])
    assert out["context_only"].sum() <= 4


def test_balance_report():
    df = frame(text=list("abcdefg"), emotion=["neutral", "joy", "surprise", "anger", "sadness",
                                               "disgust", "fear"], source="x", lang="en")
    rep = balance_report(df)
    assert rep.loc["en", "norm_entropy"] == 1.0 and rep.loc["en", "max_min_ratio"] == 1.0


def test_kk_sheet_resolution():
    df = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e"],
        "text": ["1", "2", "3", "4", "5"],
        "a1": ["joy", "joy", "fear", None, None],
        "a2": ["joy", "anger", None, None, None],
        "agreed": [None, None, None, "disgust", None],
    })
    res = resolve(df).set_index("id")
    assert res.loc["a", "status"] == "both" and res.loc["a", "emotion"] == "joy"
    assert res.loc["b", "status"] == "disagree" and pd.isna(res.loc["b", "emotion"])
    assert res.loc["c", "status"] == "single"
    assert res.loc["d", "emotion"] == "disgust"
    assert res.loc["e", "status"] == "unlabelled"
    assert stable_split("kz00001") == stable_split("kz00001")
    splits = pd.Series([stable_split(f"kz{i:05d}") for i in range(3000)]).value_counts(normalize=True)
    assert 0.75 < splits["train"] < 0.85
