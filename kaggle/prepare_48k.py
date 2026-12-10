#!/usr/bin/env python3
"""Kaggle step 1: VCTK 48 kHz smoke test + pretrained 48 kHz Vocos.

Runs on Kaggle, not on the development VPS. It:
  - finds 48 kHz VCTK audio under /kaggle/input;
  - converts/loads a small subset;
  - extracts 128-bin / hop 256 / 48 kHz mel;
  - loads kittn/vocos-mel-48khz-alpha1 and synthesizes a 48 kHz WAV;
  - writes a manifest and a few outputs to /kaggle/working.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "meanvc2-48k-prep"
OUT.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")


def install():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "vocos", "soundfile", "librosa", "numpy", "torch", "torchaudio"],
        check=True,
    )


def find_audio(limit: int = 12) -> list[Path]:
    candidates: list[Path] = []
    for root, _dirs, files in os.walk(INPUT):
        for name in files:
            if name.lower().endswith((".wav", ".flac")):
                candidates.append(Path(root) / name)
                if len(candidates) >= limit * 4:
                    break
        if len(candidates) >= limit * 4:
            break
    if not candidates:
        raise RuntimeError("No WAV/FLAC found under /kaggle/input")
    # Prefer files whose path contains wav48 (original 48 kHz VCTK).
    vctk = [p for p in candidates if "vctk" in str(p).lower() or "wav48" in str(p).lower()]
    french = [p for p in candidates if "french" in str(p).lower() or "/fr/" in str(p).lower()]
    chosen = []
    if vctk:
        chosen += vctk[: max(1, limit // 2)]
    if french:
        chosen += french[: max(1, limit // 2)]
    if not chosen:
        chosen = candidates[:limit]
    # Keep unique paths and cap the total.
    seen = set()
    unique = []
    for path in chosen:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique[:limit]


def main() -> int:
    install()
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from vocos import Vocos
    from vocos.feature_extractors import MelSpectrogramFeatures

    files = find_audio()
    print("selected", len(files), "files")
    for path in files:
        print(path, path.stat().st_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocoder = Vocos.from_pretrained("kittn/vocos-mel-48khz-alpha1").to(device).eval()
    # Same feature extractor as the pretrained 48 kHz Vocos config. Do not use
    # librosa defaults: its Slaney area normalization differs from torchaudio.
    mel_extractor = MelSpectrogramFeatures(
        sample_rate=48000, n_fft=2048, hop_length=256,
        n_mels=128, padding="center",
    ).to(device)
    manifest = []

    for index, path in enumerate(files):
        try:
            wav, sr = sf.read(path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 48000:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=48000)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.size < 4800:
                continue
            wav = wav[: 48000 * 6]  # 6 s max for a smoke test

            wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
            with torch.no_grad():
                mel_t = mel_extractor(wav_t)
            mel = mel_t.squeeze(0).cpu().numpy()
            with torch.no_grad():
                audio = vocoder.decode(mel_t).squeeze().cpu().numpy()
            audio = np.asarray(audio, dtype=np.float32)
            out_wav = OUT / f"{index:02d}_{path.stem}.wav"
            sf.write(out_wav, audio, 48000)
            manifest.append({
                "input": str(path),
                "input_rate": sr,
                "mel_shape": list(mel.shape),
                "output": str(out_wav),
                "output_rate": 48000,
                "output_samples": int(audio.size),
                "output_peak": float(np.max(np.abs(audio))),
            })
            print("OK", out_wav, manifest[-1])
        except Exception as error:
            print("FAIL", path, repr(error), file=sys.stderr)

    (OUT / "manifest.json").write_text(
        json.dumps({"files": 48000, "voices": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("done", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
