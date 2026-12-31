"""MELD audio: download the raw MELD clips once and keep only 16 kHz mono audio.

The raw archive (MELD.Raw.tar.gz, ~10 GB) holds one .mp4 per utterance, named
diaX_uttY.mp4 (X = Dialogue_ID, Y = Utterance_ID of the text CSVs). Only the
audio track is kept, as 16-bit PCM, so the whole corpus fits in ~1.3 GB:

    <audio_dir>/<split>_audio.npy      int16, all clips of the split one after another
    <audio_dir>/<split>_index.csv      dialogue_id, utterance_id, start, length (samples)

Two files per split are much faster on Google Drive than ~14k small wav files.

    python -m mer.data.meld_audio --audio_dir data/meld_audio
    python -m mer.data.meld_audio --audio_dir data/meld_audio --raw_tar /path/MELD.Raw.tar.gz
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAW_URL = "http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz"
SAMPLE_RATE = 16000
SPLITS = ["train", "dev", "test"]
# inner archive name -> split
INNER = {"train.tar.gz": "train", "dev.tar.gz": "dev", "test.tar.gz": "test"}
CLIP_RE = re.compile(r"(?:^|/)dia(\d+)_utt(\d+)\.mp4$")


def clip_key(name: str):
    """(dialogue_id, utterance_id) for 'train_splits/dia6_utt1.mp4', None for other files."""
    if Path(name).name.startswith("._"):  # macOS resource forks inside the archive
        return None
    m = CLIP_RE.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def decode_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Audio track of a video/audio file as int16 mono at sample_rate (needs ffmpeg)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode(errors="replace").strip()[-300:])
    return np.frombuffer(res.stdout, dtype=np.int16)


def pack_split(clips: dict, audio_dir: str | Path, split: str) -> pd.DataFrame:
    """Write {(dia, utt): int16 array} as <split>_audio.npy + <split>_index.csv."""
    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(clips)
    lengths = [len(clips[k]) for k in keys]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64) if keys else []
    flat = np.concatenate([clips[k] for k in keys]) if keys else np.zeros(0, np.int16)
    np.save(audio_dir / f"{split}_audio.npy", flat.astype(np.int16))
    index = pd.DataFrame({"dialogue_id": [k[0] for k in keys], "utterance_id": [k[1] for k in keys],
                          "start": starts, "length": lengths})
    index.to_csv(audio_dir / f"{split}_index.csv", index=False)
    return index


class MeldAudio:
    """Random access to the packed clips of one split (memory-mapped)."""

    def __init__(self, audio_dir: str | Path, split: str):
        audio_dir = Path(audio_dir)
        self.audio = np.load(audio_dir / f"{split}_audio.npy", mmap_mode="r")
        index = pd.read_csv(audio_dir / f"{split}_index.csv")
        self.index = {(int(d), int(u)): (int(s), int(n))
                      for d, u, s, n in index[["dialogue_id", "utterance_id", "start", "length"]].itertuples(index=False)}

    def __contains__(self, key):
        return key in self.index

    def get(self, dialogue_id: int, utterance_id: int):
        """float32 waveform in [-1, 1], or None if the clip is missing."""
        item = self.index.get((int(dialogue_id), int(utterance_id)))
        if item is None or item[1] == 0:
            return None
        start, length = item
        return np.asarray(self.audio[start:start + length], dtype=np.float32) / 32768.0


def _convert_dir(folder: Path, workers: int) -> tuple[dict, list]:
    files = {}
    for p in folder.rglob("*.mp4"):
        key = clip_key(str(p.relative_to(folder)))
        if key is not None:
            files[key] = p
    clips, failed = {}, []

    def work(item):
        key, path = item
        try:
            return key, decode_audio(path)
        except RuntimeError as err:
            return key, err

    with ThreadPoolExecutor(workers) as pool:
        for i, (key, res) in enumerate(pool.map(work, sorted(files.items()))):
            if isinstance(res, Exception) or len(res) == 0:
                failed.append({"dialogue_id": key[0], "utterance_id": key[1], "error": str(res)[:200]})
            else:
                clips[key] = res
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(files)} clips decoded")
    return clips, failed


def prepare_audio(audio_dir: str | Path, raw_tar: str | Path | None = None, url: str = RAW_URL,
                  work_dir: str | Path | None = None, workers: int = 8, keep_raw: bool = False) -> None:
    """Download (or reuse) MELD.Raw.tar.gz, decode every clip to 16 kHz mono, pack per split."""
    audio_dir = Path(audio_dir)
    if all((audio_dir / f"{s}_index.csv").exists() for s in SPLITS):
        print(f"{audio_dir}: audio already prepared")
        return
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed (apt-get install ffmpeg)")
    work = Path(work_dir or tempfile.mkdtemp(prefix="meld_raw_"))
    work.mkdir(parents=True, exist_ok=True)
    if raw_tar is None:
        raw_tar = work / "MELD.Raw.tar.gz"
        if not raw_tar.exists():
            print(f"Downloading {url} (~10 GB) ...")
            if shutil.which("wget"):  # progress bar, resumes with -c after a disconnect
                subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(raw_tar) + ".part", url], check=True)
                Path(str(raw_tar) + ".part").rename(raw_tar)
            else:
                urllib.request.urlretrieve(url, raw_tar)
    print(f"Unpacking {raw_tar} ...")
    with tarfile.open(raw_tar, "r:gz") as outer:
        for member in outer:
            split = INNER.get(Path(member.name).name)
            if split is None or (audio_dir / f"{split}_index.csv").exists():
                continue
            target = work / split
            target.mkdir(exist_ok=True)
            with tarfile.open(fileobj=outer.extractfile(member), mode="r|gz") as inner:
                inner.extractall(target, filter="data")
            print(f"{split}: decoding audio ...")
            clips, failed = _convert_dir(target, workers)
            index = pack_split(clips, audio_dir, split)
            if failed:
                pd.DataFrame(failed).to_csv(audio_dir / f"{split}_failed.csv", index=False)
            hours = index["length"].sum() / SAMPLE_RATE / 3600
            print(f"{split}: {len(index)} clips, {hours:.1f} h, {len(failed)} failed")
            shutil.rmtree(target)  # the mp4 files are not needed any more
    if not keep_raw and raw_tar == work / "MELD.Raw.tar.gz":
        Path(raw_tar).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--audio_dir", default="data/meld_audio")
    parser.add_argument("--raw_tar", default=None, help="already downloaded MELD.Raw.tar.gz")
    parser.add_argument("--url", default=RAW_URL)
    parser.add_argument("--work_dir", default=None, help="local scratch disk for the ~10 GB archive")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--keep_raw", action="store_true")
    args = parser.parse_args()
    prepare_audio(args.audio_dir, args.raw_tar, args.url, args.work_dir, args.workers, args.keep_raw)


if __name__ == "__main__":
    main()
