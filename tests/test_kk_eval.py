"""Kazakh evaluation: grouping by respondent, seen-text removal, bootstrap, report.
No model weights: predictions are written to the cache that kk_eval reads."""
import json

import numpy as np
import pandas as pd

from mer.data.meld import EMOTIONS, LABEL2ID
from mer.evaluation import kk_eval as ke


def kk_files(tmp_path):
    form = pd.DataFrame({
        "id": [f"kf_{r}_{n}" for r in ["aa11", "bb22", "cc33", "dd44"] for n in range(1, 8)],
        "text": [f"мен {r} бүгін {e} сезімдемін" for r in ["aa11", "bb22", "cc33", "dd44"] for e in EMOTIONS],
        "emotion": EMOTIONS * 4, "split": "train", "status": "author"})
    reviews = pd.DataFrame({"id": [f"kz{i:05d}" for i in range(6)],
                            "text": [f"бұл кино {i} өте жақсы" for i in range(5)] + ["мен aa11 бүгін neutral сезімдемін"],
                            "emotion": ["joy", "anger", "sadness", "neutral", "UNKNOWN", "neutral"],
                            "split": "train", "status": "both"})
    a, b = tmp_path / "kk_form_labeled.csv", tmp_path / "kk_labeled.csv"
    form.to_csv(a, index=False)
    reviews.to_csv(b, index=False)
    return a, b


def test_load_kk_groups_respondents_and_drops_bad_rows(tmp_path):
    kk = ke.load_kk(kk_files(tmp_path))
    assert len(kk) == 28 + 4  # unknown label and a repeated text dropped
    form = kk[kk["kind"] == "form"]
    assert form.groupby("group").size().eq(7).all()
    assert form.groupby("group")["split"].nunique().eq(1).all()  # one split per respondent
    assert kk.loc[kk["id"] == "kf_aa11_1", "split"].item() == ke.stable_split("aa11")
    assert kk.loc[kk["id"] == "kz00000", "split"].item() == ke.stable_split("kz00000")


def test_respondent_folds_keep_people_together(tmp_path):
    kk = ke.load_kk(kk_files(tmp_path))
    folds = ke.respondent_folds(kk, 3)
    assert kk.assign(f=folds).groupby("group")["f"].nunique().eq(1).all()
    assert set(folds) == {0, 1, 2}


def test_bootstrap_perfect_model_and_paired_difference():
    y = np.repeat(np.arange(7), 4)
    groups = np.repeat(np.arange(14), 2)
    worse = y.copy()
    worse[::3] = 0
    out = ke.cluster_bootstrap(y, {"good": y, "worse": worse}, groups, n_boot=200, reference="good")
    assert out["good"]["ci95"] == [1.0, 1.0]
    d = out["worse"]["diff_vs_reference"]
    assert d["mean"] < 0 and d["p_not_better"] == 1.0
    assert out["_n_groups"] == 14


def test_seen_kazakh_texts_from_run_config(tmp_path):
    pd.DataFrame({"text": ["Бұл ЖАҚСЫ!", "hello there"], "lang": ["kk", "en"],
                  "source": ["kk_annotated", "meld"]}).to_parquet(tmp_path / "train_full.parquet")
    cfg = {"dataset": "pooled", "pooled_dir": str(tmp_path), "pooled_file": "train_full.parquet"}
    assert ke.kk_seen_in_training(cfg) == (True, {"бұл жақсы"})
    assert ke.kk_seen_in_training({**cfg, "exclude_sources": ["kk_annotated"]}) == (False, set())
    assert ke.kk_seen_in_training({**cfg, "train_sources": ["meld"]}) == (False, set())
    assert ke.kk_seen_in_training({"dataset": "meld"}) == (False, set())
    assert ke.kk_seen_in_training({}) == (None, set())


def fake_run(tmp_path, name, cfg, kk, out, correct_every=1, pooled=None):
    run = tmp_path / "runs" / name
    (run / "best_model").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    mdir = out / name
    mdir.mkdir(parents=True)
    probs = np.full((len(kk), 7), 0.01)
    labels = kk["label"].to_numpy()
    pred = np.where(np.arange(len(kk)) % correct_every == 0, labels, (labels + 1) % 7)
    probs[np.arange(len(kk)), pred] = 0.94
    ke.with_probs(kk[["id", "label"]], probs).to_csv(mdir / "kk_predictions.csv", index=False)
    if pooled is not None:
        pooled.to_csv(mdir / "pooled_predictions.csv", index=False)
    return f"{name}={run}"


def test_main_from_cached_predictions(tmp_path):
    files = kk_files(tmp_path)
    kk = ke.load_kk(files)
    out = tmp_path / "out"
    pooled = pd.DataFrame({"lang": ["en"] * 7 + ["ru"] * 7, "source": ["meld"] * 7 + ["cedr"] * 7,
                           "label": list(range(7)) * 2, "pred": list(range(7)) + [0] * 7})
    a = fake_run(tmp_path, "xlmr_meld", {"dataset": "meld", "model_name": "x"}, kk, out, pooled=pooled)
    b = fake_run(tmp_path, "xlmr_nokk", {"dataset": "pooled", "exclude_sources": ["kk_annotated"],
                                         "model_name": "x"}, kk, out, correct_every=2, pooled=pooled)
    ke.main(["--kk", *map(str, files), "--model", a, "--model", b, "--out", str(out),
             "--n_boot", "50", "--write_folds", "3"])
    res = json.loads((out / "results.json").read_text())
    assert res["models"]["xlmr_meld"]["kk"]["all"]["weighted_f1"] == 1.0
    assert res["models"]["xlmr_nokk"]["kk"]["all"]["weighted_f1"] < 1.0
    assert res["models"]["xlmr_meld"]["pooled"]["en"]["weighted_f1"] == 1.0
    assert res["models"]["xlmr_nokk"]["saw_kk"] is False
    assert res["kk_set"]["n_respondents"] == 4 and res["kk_set"]["removed_seen"] == 0
    assert "diff_vs_reference" in res["models"]["xlmr_nokk"]["kk"]["bootstrap"]
    table = (out / "comparison.md").read_text()
    assert "xlmr_nokk" in table and "majority class (floor)" in table
    assert len(pd.read_csv(out / "kk_folds.csv")) == len(kk)


def test_main_removes_texts_a_model_trained_on(tmp_path):
    files = kk_files(tmp_path)
    kk = ke.load_kk(files)
    pool = tmp_path / "pool"
    pool.mkdir()
    pd.DataFrame({"text": [kk["text"].iloc[0]], "lang": ["kk"], "source": ["kk_annotated"]}).to_parquet(
        pool / "train_full.parquet")
    out = tmp_path / "out"
    a = fake_run(tmp_path, "xlmr_pooled", {"dataset": "pooled", "pooled_file": "train_full.parquet",
                                           "model_name": "x"}, kk, out)
    ke.main(["--kk", *map(str, files), "--model", a, "--out", str(out), "--pooled_dir", str(pool),
             "--no_pooled", "--n_boot", "20"])
    res = json.loads((out / "results.json").read_text())
    assert res["kk_set"]["removed_seen"] == 1 and res["kk_set"]["n_rows"] == len(kk) - 1
    assert res["models"]["xlmr_pooled"]["saw_kk"] is True


def test_label_ids_match_meld_order():
    assert [LABEL2ID[e] for e in EMOTIONS] == list(range(7))


def test_load_pooled_can_leave_out_kazakh(tmp_path):
    from mer.data.pooled import load_pooled
    pd.DataFrame({"dialogue_id": [None, None], "utterance_id": [0, 0], "speaker": ["", ""],
                  "text": ["a b c d", "мен келдім"], "emotion": ["joy", "fear"], "source": ["meld", "kk_annotated"],
                  "lang": ["en", "kk"], "weak": [False, False]}).to_parquet(tmp_path / "train.parquet")
    out = load_pooled(tmp_path, "train", exclude_sources=["kk_annotated", "not_there"])
    assert out["lang"].tolist() == ["en"]
