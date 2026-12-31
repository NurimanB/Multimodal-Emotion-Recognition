"""Utterance features from a frozen speech encoder (wav2vec2 / HuBERT / WavLM / XLS-R).

Every hidden layer is mean-pooled over time, so one clip becomes an
(n_layers + 1) x hidden_size matrix. The head in mer.audio.train learns how to
mix the layers (SUPERB-style weighted sum), so the encoder runs only once per
clip and the head trains in minutes, even on CPU.

Features are cached as float16 next to the audio:
    <features_dir>/<split>.npy        N x (L + 1) x D, rows in MELD CSV order
    <features_dir>/<split>_meta.json  model, sample ids, which clips are missing
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mer.data.meld_audio import SAMPLE_RATE, MeldAudio


def load_encoder(model_name: str, device: str):
    from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2FeatureExtractor

    try:
        extractor = AutoFeatureExtractor.from_pretrained(model_name)
    except (OSError, ValueError):  # some checkpoints ship no preprocessor_config.json
        extractor = Wav2Vec2FeatureExtractor(sampling_rate=SAMPLE_RATE, do_normalize=True)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    return extractor, model


@torch.no_grad()
def clip_features(model, extractor, wave: np.ndarray, device: str, max_seconds: float,
                  min_seconds: float = 0.5, fp16: bool = False) -> np.ndarray:
    """(L + 1) x D mean-pooled hidden states of one waveform."""
    wave = wave[: int(max_seconds * SAMPLE_RATE)]
    if len(wave) < min_seconds * SAMPLE_RATE:  # very short clips: pad with silence
        wave = np.pad(wave, (0, int(min_seconds * SAMPLE_RATE) - len(wave)))
    inputs = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    values = inputs["input_values"].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
        out = model(values, output_hidden_states=True)
    hidden = torch.stack(out.hidden_states, dim=1)[0]  # (L + 1) x T x D
    return hidden.float().mean(dim=1).cpu().numpy()


def extract_split(model, extractor, frame, audio: MeldAudio, device: str, max_seconds: float,
                  fp16: bool = False, log_every: int = 1000):
    """Features for every row of a MELD split frame; missing clips get zeros and are listed."""
    feats, missing = None, []
    for i, (d, u) in enumerate(zip(frame["dialogue_id"], frame["utterance_id"])):
        wave = audio.get(d, u)
        if wave is None:
            missing.append(i)
            continue
        f = clip_features(model, extractor, wave, device, max_seconds, fp16=fp16)
        if feats is None:
            feats = np.zeros((len(frame),) + f.shape, dtype=np.float16)
        feats[i] = f.astype(np.float16)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(frame)} clips")
    if feats is None:
        raise RuntimeError("no audio found for this split")
    return feats, missing


def cached_features(cfg, split, frame, ids):
    """Load cached features of a split, or extract and cache them."""
    fdir = Path(cfg["features_dir"])
    path, meta_path = fdir / f"{split}.npy", fdir / f"{split}_meta.json"
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["model_name"] == cfg["model_name"] and meta["ids"] == ids \
                and meta["max_seconds"] == cfg["max_seconds"]:
            return np.load(path, mmap_mode="r"), meta["missing"]
        print(f"{path}: cached features are for another model/subset, extracting again")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not hasattr(cached_features, "_encoder"):
        print(f"Loading encoder {cfg['model_name']} on {device}")
        cached_features._encoder = load_encoder(cfg["model_name"], device)
    extractor, model = cached_features._encoder
    print(f"{split}: extracting features for {len(frame)} clips ...")
    feats, missing = extract_split(model, extractor, frame, MeldAudio(cfg["audio_dir"], split), device,
                                   cfg["max_seconds"], fp16=device == "cuda" and cfg["fp16"])
    fdir.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    meta_path.write_text(json.dumps({"model_name": cfg["model_name"], "max_seconds": cfg["max_seconds"],
                                     "shape": list(feats.shape), "missing": missing, "ids": ids}))
    return feats, missing
