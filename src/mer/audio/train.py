"""Audio-only emotion recognition on MELD: frozen speech encoder + small trained head.

    python -m mer.data.meld_audio --audio_dir data/meld_audio        # once, ~10 GB download
    python -m mer.audio.train --config configs/audio_wavlm_large.yaml
    python -m mer.audio.train --config configs/audio_wavlm_large.yaml seed=2 lr=5e-4

Step 1 (once per encoder, cached in features_dir): every hidden layer of the
frozen encoder is mean-pooled per utterance. Step 2 (minutes): a head learns a
softmax-weighted sum of the layers, then a 2-layer MLP gives the 7 MELD
emotions. The best epoch is chosen on dev weighted F1, test is scored once.

Outputs (same layout as mer.text.train, so scripts/fusion_eval.py can combine
the runs): results.json, config.json, {dev,test}_probs.npy / _labels.npy /
_ids.json / _predictions.csv. Rows whose clip is missing get the train class
prior as prediction and are counted in results.json.

Any key=value after the config path overrides the YAML value.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn

from mer.audio.features import cached_features
from mer.data.meld import EMOTIONS, download_meld, load_split
from mer.evaluation.artifacts import runtime_info, sample_ids, save_split, write_json

DEFAULTS = {
    "model_name": "microsoft/wavlm-large",
    "data_dir": "data/meld",  # MELD text CSVs (labels, ids)
    "audio_dir": "data/meld_audio",  # output of python -m mer.data.meld_audio
    "features_dir": "data/meld_audio/features/wavlm_large",
    "output_dir": "outputs/audio_run",
    "max_seconds": 15.0,  # longer clips are cut (MELD median is ~2.5 s)
    "fp16": True,  # encoder in half precision on GPU (feature extraction only)
    "layers": "all",  # "all" = learned weighted sum, or one layer index, e.g. 12
    "hidden": 256,
    "dropout": 0.3,
    "epochs": 40,
    "lr": 1.0e-3,
    "weight_decay": 1.0e-3,
    "batch_size": 64,
    "class_weights": True,
    "class_weight_power": 0.5,  # 1.0 = inverse frequency, 0.5 = its square root
    "focal_gamma": 0.0,
    "early_stopping_patience": 8,
    "seed": 42,
    "limit_train": None,  # first N rows only (smoke tests)
    "limit_eval": None,
    "evaluate_test": True,
    "save_probs": True,
}


class LayerMixHead(nn.Module):
    """Softmax-weighted sum over encoder layers, then LayerNorm + MLP."""

    def __init__(self, n_layers: int, dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, n_classes),
        )

    def layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, x):  # x: B x L x D
        mixed = (self.layer_weights()[None, :, None] * x).sum(dim=1)
        return self.mlp(mixed)


def parse_config(defaults=DEFAULTS):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value pairs")
    args = parser.parse_args()
    cfg = dict(defaults)
    cfg.update(yaml.safe_load(Path(args.config).read_text()) or {})
    for item in args.overrides:
        key, value = item.split("=", 1)
        if key not in defaults:
            raise KeyError(f"Unknown config key: {key}")
        cfg[key] = yaml.safe_load(value)
    return cfg


def select_layers(feats, layers):
    x = torch.as_tensor(np.asarray(feats, dtype=np.float32))
    return x if layers == "all" else x[:, [int(layers)], :]


def loss_fn(logits, labels, weight, gamma):
    if gamma > 0:
        logp = torch.log_softmax(logits, -1).gather(1, labels[:, None]).squeeze(1)
        loss = -((1 - logp.exp()) ** gamma) * logp
        if weight is not None:
            loss = loss * weight[labels]
        return loss.mean()
    return nn.functional.cross_entropy(logits, labels, weight=weight)


@torch.no_grad()
def predict(head, x, device, batch=512):
    head.eval()
    out = [torch.softmax(head(x[i:i + batch].to(device)), -1).cpu() for i in range(0, len(x), batch)]
    return torch.cat(out).numpy().astype(np.float64)


def fill_missing(probs, missing, prior):
    probs = probs.copy()
    if missing:
        probs[missing] = prior
    return probs / probs.sum(axis=1, keepdims=True)


def train_head(cfg, x_train, y_train, x_dev, y_dev, dev_missing, prior, device):
    torch.manual_seed(cfg["seed"])
    head = LayerMixHead(x_train.shape[1], x_train.shape[2], cfg["hidden"], len(EMOTIONS),
                        cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    weight = None
    if cfg["class_weights"]:
        counts = np.bincount(y_train.numpy(), minlength=len(EMOTIONS)).astype(float)
        w = (counts.sum() / (len(EMOTIONS) * np.maximum(counts, 1))) ** cfg["class_weight_power"]
        weight = torch.tensor(w, dtype=torch.float, device=device)
        print("Class weights:", dict(zip(EMOTIONS, np.round(w, 2))))
    gen = torch.Generator().manual_seed(cfg["seed"])
    best, best_state, history, bad = -1.0, None, [], 0
    for epoch in range(1, cfg["epochs"] + 1):
        head.train()
        perm = torch.randperm(len(x_train), generator=gen)
        total = 0.0
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            loss = loss_fn(head(x_train[idx].to(device)), y_train[idx].to(device), weight, cfg["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        dev_probs = fill_missing(predict(head, x_dev, device), dev_missing, prior)
        wf1 = f1_score(y_dev, dev_probs.argmax(1), average="weighted")
        history.append({"epoch": epoch, "train_loss": round(total / len(perm), 4), "dev_weighted_f1": round(wf1, 4)})
        print(f"epoch {epoch:3d}  loss {total / len(perm):.4f}  dev wF1 {wf1:.4f}")
        if wf1 > best:
            best, best_state, bad = wf1, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                print(f"early stopping after epoch {epoch}")
                break
    head.load_state_dict(best_state)
    return head, best, history


def main():
    cfg = parse_config()
    np.random.seed(cfg["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg)
    download_meld(cfg["data_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    frames, feats, missing = {}, {}, {}
    splits = ["train", "dev"] + (["test"] if cfg["evaluate_test"] else [])
    start = time.time()
    for split in splits:
        frame = load_split(cfg["data_dir"], split)
        limit = cfg["limit_train"] if split == "train" else cfg["limit_eval"]
        if limit:
            frame = frame.iloc[:limit].reset_index(drop=True)
        frames[split] = frame
        feats[split], missing[split] = cached_features(cfg, split, frame, sample_ids(frame))
        print(f"{split}: {len(frame)} rows, features {tuple(feats[split].shape)}, {len(missing[split])} missing clips")
    extract_minutes = (time.time() - start) / 60

    keep = np.setdiff1d(np.arange(len(frames["train"])), missing["train"])
    x_train = select_layers(feats["train"], cfg["layers"])[keep]
    y_train = torch.as_tensor(frames["train"]["label"].to_numpy()[keep])
    prior = np.bincount(y_train.numpy(), minlength=len(EMOTIONS)) / len(y_train)
    x = {s: select_layers(feats[s], cfg["layers"]) for s in splits if s != "train"}
    y = {s: frames[s]["label"].to_numpy() for s in splits}

    start = time.time()
    head, best, history = train_head(cfg, x_train, y_train, x["dev"], y["dev"], missing["dev"], prior, device)
    results = {"model_name": cfg["model_name"], "layers": cfg["layers"],
               "feature_minutes": round(extract_minutes, 2), "train_minutes": round((time.time() - start) / 60, 2),
               "best_validation_metric": best, "checkpoint_selection": "highest dev weighted F1; early stopping on dev",
               "missing_clips": {s: len(missing[s]) for s in splits}, "history": history}
    if cfg["layers"] == "all":
        lw = head.layer_weights().detach().cpu().numpy()
        results["layer_weights"] = [round(float(v), 4) for v in lw]
        print("Layer weights (top 5):", {int(i): round(float(lw[i]), 3) for i in np.argsort(-lw)[:5]})
    for split in [s for s in splits if s != "train"]:
        probs = fill_missing(predict(head, x[split], device), missing[split], prior)
        if cfg["save_probs"]:
            score = save_split(out, split, frames[split], probs)
        else:
            from mer.evaluation.artifacts import metrics
            score = metrics(y[split], probs)
        results[split] = score
        print(f"{split} weighted F1: {score['weighted_f1']:.4f}  macro F1: {score['macro_f1']:.4f}")
    results["hardware"] = runtime_info(head)
    write_json(out / "results.json", results)
    torch.save(head.state_dict(), out / "head.pt")  # small (~1 MB)
    print(f"Results saved to {out / 'results.json'}")


if __name__ == "__main__":
    main()
