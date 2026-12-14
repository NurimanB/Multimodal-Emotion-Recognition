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
        "id": ["a", "b", "c", "d", "e", "f"],
        "text": ["1", "2", "3", "4", "5", "6"],
        "a1": ["joy", "joy", "fear", None, None, "unclear"],
        "a2": ["joy", "anger", None, None, None, "joy"],
        "agreed": [None, None, None, "disgust", None, None],
    })
    res = resolve(df).set_index("id")
    assert res.loc["a", "status"] == "both" and res.loc["a", "emotion"] == "joy"
    assert res.loc["b", "status"] == "disagree" and pd.isna(res.loc["b", "emotion"])
    assert res.loc["c", "status"] == "single"
    assert res.loc["d", "emotion"] == "disgust"
    assert res.loc["e", "status"] == "unlabelled"
    assert res.loc["f", "status"] == "unclear" and pd.isna(res.loc["f", "emotion"])
    assert stable_split("kz00001") == stable_split("kz00001")
    splits = pd.Series([stable_split(f"kz{i:05d}") for i in range(3000)]).value_counts(normalize=True)
    assert 0.75 < splits["train"] < 0.85


def test_pooled_sampler_weights():
    from mer.data.pooled import balanced_weights, expected_mix
    df = frame(text=[f"t{i}" for i in range(130)],
               emotion=["joy"] * 90 + ["fear"] * 10 + ["joy"] * 20 + ["fear"] * 10,
               source="x", lang=["en"] * 100 + ["ru"] * 30)
    df["label"] = df["emotion"].map({"joy": 1, "fear": 6})
    w = balanced_weights(df, class_power=1.0, language_power=0.0)
    mix = expected_mix(df, w)
    assert np.allclose(mix.values, 25.0)  # 2 languages x 2 classes, all equal
    w = balanced_weights(df, class_power=1.0, language_power=1.0)
    mix = expected_mix(df, w)
    assert np.isclose(mix.loc["en"].sum(), 100 * 100 / 130, atol=0.02)
    assert np.isclose(mix.loc["en", "joy"], mix.loc["en", "fear"])


def test_load_pooled_drops_context_rows(tmp_path):
    from mer.data.meld import add_context
    from mer.data.pooled import drop_context_rows, load_pooled
    df = frame(text=["a", "b", "c", "tweet"], emotion=["joy", "joy", "fear", "anger"],
               source=["dailydialog"] * 3 + ["carer"], lang="en",
               dialogue_id=["d1", "d1", "d1", None], utterance_id=[0, 1, 2, None],
               speaker=["A", "B", "A", None])
    df["context_only"] = [True, False, False, False]
    df.to_parquet(tmp_path / "train_full.parquet")
    out = load_pooled(tmp_path, "train", file="train_full.parquet")
    ctx = drop_context_rows(add_context(out, n_context=2, sep=" | "))
    assert len(ctx) == 3
    b = ctx[ctx["utterance"] == "b"].iloc[0]
    assert b["context"] == "A: a" and b["target"] == "B: b"
    tweet = ctx[ctx["utterance"] == "tweet"].iloc[0]
    assert tweet["context"] == "" and tweet["target"] == "tweet"
