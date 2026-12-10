#!/usr/bin/env python3
"""Kaggle CPU: build MeanVC2 48k training features from VCTK + French.

For a small subset:
  - 16 kHz mono WAV for BN and speaker encoder;
  - BN .npy (40 ms) via MeanVC2 fastu2pp_80ms;
  - xvector .npy (256) via the MeanVC2 speaker encoder ONNX;
  - 48 kHz 128-bin mel .npy (hop 256) via Vocos feature extractor;
  - train.list for the MeanVC2 trainer.

Outputs /kaggle/working/features.zip. No model training here.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
FEAT = WORK / "features"
INPUT = Path("/kaggle/input")
LIMIT = int(os.environ.get("LIMIT", "64"))


def run(command):
    print("+", " ".join(map(str, command)))
    subprocess.run(command, check=True)


def install():
    run([sys.executable, "-m", "pip", "install", "-q",
         "onnxruntime", "soundfile", "librosa", "torch", "torchaudio",
         "huggingface_hub", "vocos"])


def find_audio():
    vctk, french = [], []
    stop = False
    for root, _dirs, files in os.walk(INPUT):
        for name in files:
            if not name.lower().endswith((".wav", ".flac", ".mp3")):
                continue
            path = Path(root) / name
            text = str(path).lower()
            if "vctk" in text or "wav48" in text:
                vctk.append(path)
            elif ("common_voice_fr" in text or "common-voice" in text
                  or "french" in text or "/fr/" in text):
                french.append(path)
            if len(vctk) >= LIMIT and len(french) >= LIMIT:
                stop = True
                break
        if stop:
            break
    half = max(1, LIMIT // 2)
    chosen = vctk[:half] + french[:half]
    if len(chosen) < LIMIT:
        chosen += [p for p in vctk[half:] + french[half:] if p not in chosen][:LIMIT - len(chosen)]
    return chosen[:LIMIT]


def main() -> int:
    install()
    import numpy as np
    import soundfile as sf
    import librosa
    import torch
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from vocos.feature_extractors import MelSpectrogramFeatures

    files = find_audio()
    print("selected", len(files))
    if not files:
        raise RuntimeError("no audio found")
    FEAT.mkdir(parents=True, exist_ok=True)
    wav16 = WORK / "wav16"
    wav16.mkdir(exist_ok=True)
    bns = FEAT / "bn"
    mels = FEAT / "mel"
    xvs = FEAT / "xvector"
    for d in (bns, mels, xvs):
        d.mkdir(exist_ok=True)

    repo = WORK / "MeanVC2"
    if not repo.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ASLP-lab/MeanVC2.git", str(repo)])
    ckpt = repo / "preprocess/ckpts/fastu2pp_80ms.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        shutil.copy(hf_hub_download("ASLP-lab/MeanVC2", "fastu2pp_80ms.pt"), ckpt)

    speaker_path = WORK / "speaker.int8.onnx"
    if not speaker_path.exists():
        shutil.copy(
            hf_hub_download("kiarina/MeanVC2-ONNX", "speaker/speaker.int8.onnx"),
            speaker_path,
        )
    speaker = ort.InferenceSession(str(speaker_path), providers=["CPUExecutionProvider"])
    mel_extractor = MelSpectrogramFeatures(
        sample_rate=48000, n_fft=2048, hop_length=256,
        n_mels=128, padding="center",
    )

    manifest = []
    for idx, source in enumerate(files):
        try:
            try:
                wav, sr = sf.read(source, dtype="float32", always_2d=False)
            except Exception:
                wav, sr = librosa.load(str(source), sr=None, mono=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.size < 4800:
                continue
            peak = float(np.max(np.abs(wav)))
            if peak > 1:
                wav = wav / peak
            wav = wav[: 48000 * 8]
            uid = f"v{idx:02d}_" + source.stem.replace(" ", "_")
            wav16_path = wav16 / f"{uid}.wav"
            wav16k = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sf.write(wav16_path, wav16k, 16000)
            manifest.append({"uid": uid, "source": str(source), "input_rate": sr})
        except Exception as error:
            print("skip", source, repr(error))
    print("converted", len(manifest))

    # BN extraction
    run([sys.executable, str(repo / "preprocess/extract_bn_80ms.py"),
         "--input_dir", str(wav16), "--output_dir", str(bns), "--device", "cpu"])

    for item in manifest:
        uid = item["uid"]
        wav, sr = sf.read(wav16 / f"{uid}.wav", dtype="float32", always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        emb = speaker.run(None, {"wav": wav.reshape(1, -1).astype(np.float32)})[0][0]
        np.save(xvs / f"{uid}.npy", np.asarray(emb, dtype=np.float32))
        try:
            wav48, src_sr = sf.read(item["source"], dtype="float32", always_2d=False)
        except Exception:
            wav48, src_sr = librosa.load(str(item["source"]), sr=None, mono=False)
        if wav48.ndim > 1:
            wav48 = wav48.mean(axis=1)
        wav48 = np.asarray(wav48, dtype=np.float32)
        if src_sr != 48000:
            wav48 = librosa.resample(wav48, orig_sr=src_sr, target_sr=48000)
        wav48 = np.asarray(wav48, dtype=np.float32)[: 48000 * 8]
        peak = float(np.max(np.abs(wav48))) if wav48.size else 0.0
        if peak > 1:
            wav48 = wav48 / peak
        mel = mel_extractor(torch.from_numpy(wav48).unsqueeze(0)).squeeze(0).transpose(0, 1)
        np.save(mels / f"{uid}.npy", mel.numpy().astype(np.float32))
        print("features", uid, "bn", np.load(bns / f"{uid}.npy").shape,
              "mel", np.load(mels / f"{uid}.npy").shape)

    lines = []
    for item in manifest:
        uid = item["uid"]
        if all([(bns / f"{uid}.npy").exists(),
                (mels / f"{uid}.npy").exists(),
                (xvs / f"{uid}.npy").exists()]):
            lines.append(f"{uid}|{bns / (uid + '.npy')}|{mels / (uid + '.npy')}|{xvs / (uid + '.npy')}")
    (FEAT / "train.list").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (FEAT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(WORK / "features.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in FEAT.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(FEAT.parent))
    print("done", len(lines), "lines", WORK / "features.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
