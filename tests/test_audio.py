import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch

from mer.audio.features import extract_split
from mer.audio.train import LayerMixHead, fill_missing, select_layers
from mer.data.meld_audio import MeldAudio, clip_key, decode_audio, pack_split


def test_clip_key():
    assert clip_key("train_splits/dia6_utt1.mp4") == (6, 1)
    assert clip_key("output_repeated_splits_test/dia0_utt12.mp4") == (0, 12)
    assert clip_key("train_splits/._dia6_utt1.mp4") is None
    assert clip_key("train_splits/final_videos_test.txt") is None


def test_pack_and_read(tmp_path):
    clips = {(1, 0): np.arange(5, dtype=np.int16), (0, 1): np.full(3, 16384, np.int16)}
    index = pack_split(clips, tmp_path, "dev")
    assert list(zip(index.dialogue_id, index.utterance_id)) == [(0, 1), (1, 0)]
    audio = MeldAudio(tmp_path, "dev")
    assert np.allclose(audio.get(0, 1), 0.5)
    assert np.allclose(audio.get(1, 0) * 32768, np.arange(5))
    assert audio.get(9, 9) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_decode_audio_from_video(tmp_path):
    video = tmp_path / "dia0_utt0.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=44100",
                    "-f", "lavfi", "-i", "color=size=32x32:duration=1", "-ac", "2", "-shortest", str(video)], check=True)
    wave = decode_audio(video)
    assert wave.dtype == np.int16 and abs(len(wave) - 16000) < 1600


def test_extract_split_with_tiny_encoder(tmp_path):
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    config = Wav2Vec2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                            conv_dim=(8, 8), conv_stride=(5, 4), conv_kernel=(10, 4), num_feat_extract_layers=2,
                            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2)
    model = Wav2Vec2Model(config).eval()
    extractor = Wav2Vec2FeatureExtractor(sampling_rate=16000)
    rng = np.random.default_rng(0)
    pack_split({(0, 0): (rng.normal(size=8000) * 3000).astype(np.int16),
                (0, 2): (rng.normal(size=100) * 3000).astype(np.int16)}, tmp_path, "train")
    frame = pd.DataFrame({"dialogue_id": [0, 0, 0], "utterance_id": [0, 1, 2]})
    feats, missing = extract_split(model, extractor, frame, MeldAudio(tmp_path, "train"), "cpu", max_seconds=0.3)
    assert feats.shape == (3, 3, 16) and feats.dtype == np.float16
    assert missing == [1] and not feats[1].any() and feats[0].any() and feats[2].any()


def test_head_and_missing_fill():
    x = select_layers(np.random.rand(4, 3, 8).astype(np.float16), "all")
    head = LayerMixHead(3, 8, 16, 7, 0.0)
    assert head(x).shape == (4, 7)
    assert torch.allclose(head.layer_weights().sum(), torch.tensor(1.0))
    assert select_layers(np.zeros((2, 3, 8)), 1).shape == (2, 1, 8)
    prior = np.full(7, 1 / 7)
    probs = fill_missing(np.eye(7)[[0, 1]], [1], prior)
    assert np.allclose(probs[1], prior) and probs[0, 0] == 1


def test_fusion_search(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fusion_eval", "scripts/fusion_eval.py")
    fusion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion)
    y = np.array([0, 1, 2, 3])
    p_text = np.full((4, 7), 0.1)
    p_text[np.arange(4), [0, 1, 0, 0]] = 0.4  # text gets rows 2 and 3 wrong
    p_audio = np.full((4, 7), 0.1)
    p_audio[np.arange(4), [0, 1, 2, 3]] = 0.4
    p_text /= p_text.sum(1, keepdims=True)
    p_audio /= p_audio.sum(1, keepdims=True)
    w, b = fusion.search(y, p_text, p_audio, [0.0, 0.5, 1.0], [0.0])
    assert w > 0
    for name, p in [("t", p_text), ("a", p_audio)]:
        run = tmp_path / name
        run.mkdir()
        np.save(run / "dev_probs.npy", p)
        np.save(run / "dev_labels.npy", y)
        (run / "dev_ids.json").write_text(json.dumps(["0:0", "0:1", "0:2", "0:3"]))
    labels, ids, mean = fusion.load_modality([tmp_path / "t", tmp_path / "a"], "dev")
    assert np.allclose(mean, (p_text + p_audio) / 2) and ids[0] == "0:0"
