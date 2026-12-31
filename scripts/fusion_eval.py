"""Late fusion of text and audio runs on MELD.

Each run directory is an output_dir of mer.text.train or mer.audio.train with
{dev,test}_probs.npy and _labels.npy (save_probs on, no limit_eval). Runs of one
modality are averaged first; then

    log p = (1 - w) * log p_text + w * log p_audio   (+ neutral bias)

The audio weight w and the neutral bias are chosen on dev only and applied
unchanged to test.

Usage:
    python scripts/fusion_eval.py --text outputs/text_roberta_large_ctx3_improved_s1 \
        --audio outputs/audio_wavlm_large outputs/audio_hubert_large
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

NEUTRAL = 0  # label order in mer.data.meld.EMOTIONS


def scores(labels, logp, bias=0.0):
    logp = logp.copy()
    logp[:, NEUTRAL] += bias
    preds = logp.argmax(-1)
    return {"weighted_f1": round(f1_score(labels, preds, average="weighted"), 4),
            "macro_f1": round(f1_score(labels, preds, average="macro"), 4),
            "accuracy": round(accuracy_score(labels, preds), 4)}


def load_modality(runs, split, ref_labels=None, ref_ids=None):
    """Mean probabilities of the runs; every run must hold the same rows in the same order."""
    probs = []
    for run in runs:
        run = Path(run)
        labels = np.load(run / f"{split}_labels.npy")
        if ref_labels is None:
            ref_labels = labels
        if not np.array_equal(labels, ref_labels):
            raise ValueError(f"{run}: {split} rows differ from the other runs")
        ids_path = run / f"{split}_ids.json"
        if ids_path.exists():
            ids = json.loads(ids_path.read_text())
            if ref_ids is not None and ids != ref_ids:
                raise ValueError(f"{run}: {split} sample ids differ from the other runs")
            ref_ids = ids
        probs.append(np.load(run / f"{split}_probs.npy").astype(np.float64))
    return ref_labels, ref_ids, np.mean(probs, axis=0)


def fuse(p_text, p_audio, w):
    return (1 - w) * np.log(p_text + 1e-9) + w * np.log(p_audio + 1e-9)


def search(dev_y, dev_t, dev_a, weights, biases):
    """Best (w, bias) on dev; ties go to the smaller audio weight and bias."""
    return max(((w, b) for w in weights for b in biases),
               key=lambda wb: (scores(dev_y, fuse(dev_t, dev_a, wb[0]), wb[1])["weighted_f1"],
                               -wb[0], -abs(wb[1])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", nargs="+", required=True, help="text run directories")
    parser.add_argument("--audio", nargs="+", required=True, help="audio run directories")
    parser.add_argument("--out", default=None, help="optional json file for the scores")
    args = parser.parse_args()

    data = {}
    for split in ["dev", "test"]:
        y, ids, p_t = load_modality(args.text, split)
        _, _, p_a = load_modality(args.audio, split, y, ids)
        data[split] = (y, p_t, p_a)

    report = {}
    for split, (y, p_t, p_a) in data.items():
        report[f"text_{split}"] = scores(y, np.log(p_t + 1e-9))
        report[f"audio_{split}"] = scores(y, np.log(p_a + 1e-9))
    weights = np.round(np.arange(0.0, 1.001, 0.05), 2)
    biases = np.round(np.arange(-1.0, 1.001, 0.1), 2)
    w, b = search(*data["dev"], weights, biases)
    w_only, b_only = search(*data["dev"], [0.0], biases)
    report["text_only_bias"] = {"bias": float(b_only),
                                "test": scores(data["test"][0], fuse(*data["test"][1:], 0.0), b_only)}
    report["fusion"] = {"audio_weight": float(w), "neutral_bias": float(b),
                        "dev": scores(data["dev"][0], fuse(*data["dev"][1:], w), b),
                        "test": scores(data["test"][0], fuse(*data["test"][1:], w), b)}
    for key in ["text_test", "audio_test"]:
        print(f"{key:<14} {report[key]}")
    print(f"text + bias {b_only:+.1f}  test {report['text_only_bias']['test']}")
    print(f"fusion w_audio={w:.2f} bias {b:+.1f} (chosen on dev)  dev {report['fusion']['dev']}"
          f"  test {report['fusion']['test']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
