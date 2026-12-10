#!/usr/bin/env python3
"""Kaggle CPU: build MeanVC2 48k training features from VCTK + French.

Produces, for a larger subset:
  - 16 kHz mono WAV for BN and speaker encoder;
  - BN .npy (40 ms) via MeanVC2 fastu2pp_80ms;
  - xvector .npy (256) via the MeanVC2 speaker encoder ONNX;
  - 48 kHz 128-bin mel .npy (hop 256) via the Vocos feature extractor;
  - global z-score mel stats, then mel normalized to mean 0 / std 1;
  - train.list for the MeanVC2 trainer.

Outputs /kaggle/working/features.zip, mel_stats.json, manifest.json and one
Vocos sanity WAV. No model training here.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

WORK = Path("/kaggle/working")
FEAT = WORK / "features"
INPUT = Path("/kaggle/input")
LIMIT_EN = int(os.environ.get("LIMIT_EN", "800"))
LIMIT_FR = int(os.environ.get("LIMIT_FR", "1600"))
USE_MANIFEST = os.environ.get("USE_MANIFEST", "1") != "0"
PART = os.environ.get("PART", "")


def run(command):
    print("+", " ".join(map(str, command)))
    subprocess.run(command, check=True)


def install():
    run([sys.executable, "-m", "pip", "install", "-q",
         "onnxruntime", "soundfile", "librosa", "torch", "torchaudio",
         "huggingface_hub", "vocos"])


def french_from_manifest():
    """Balanced French selection from the Common Voice manifest."""
    manifests = list(INPUT.rglob("manifest.jsonl"))
    if not manifests:
        return None
    root = manifests[0].parent
    clips = root / "clips"
    by_speaker = defaultdict(list)
    with manifests[0].open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                duration = float(item.get("duration_s") or 0.0)
            except Exception:
                continue
            if duration < 2.0 or duration > 8.0:
                continue
            name = item.get("path")
            if not name:
                continue
            speaker = item.get("speaker_id")
            if speaker is None:
                speaker = item.get("client_id")
            by_speaker[str(speaker)].append((duration, clips / name))
    print("manifest speakers=", len(by_speaker))
    for speaker in by_speaker:
        by_speaker[speaker].sort(key=lambda pair: -pair[0])
    speakers = sorted(by_speaker)
    chosen = []
    rank = 0
    while len(chosen) < LIMIT_FR:
        added = False
        for speaker in speakers:
            items = by_speaker[speaker]
            if rank < len(items):
                chosen.append(items[rank][1])
                added = True
                if len(chosen) >= LIMIT_FR:
                    break
        if not added:
            break
        rank += 1
    print("manifest french chosen=", len(chosen))
    return chosen


def find_audio():
    """Collect VCTK + French paths, then sample them without clustering."""
    vctk = []
    for root, dirs, files in os.walk(INPUT):
        root_l = root.lower()
        # Never descend into the 673k-clip French folder when the manifest
        # already gives direct paths.
        if "common-voice" in root_l or root_l.endswith("/clips"):
            dirs[:] = []
            continue
        for name in files:
            if not name.lower().endswith((".wav", ".flac", ".mp3")):
                continue
            path = Path(root) / name
            text = str(path).lower()
            if "vctk" in text or "wav48" in text:
                vctk.append(path)
    print("found vctk=", len(vctk))

    # VCTK: round-robin over speaker folders so we do not take 800 files
    # from the first three speakers.
    by_speaker = defaultdict(list)
    for path in sorted(set(vctk)):
        by_speaker[path.parent.name].append(path)
    speakers = sorted(by_speaker)
    chosen_en = []
    rank = 0
    while len(chosen_en) < LIMIT_EN:
        added = False
        for speaker in speakers:
            files = by_speaker[speaker]
            if rank < len(files):
                chosen_en.append(files[rank])
                added = True
                if len(chosen_en) >= LIMIT_EN:
                    break
        if not added:
            break
        rank += 1

    chosen_fr = french_from_manifest() if USE_MANIFEST else None
    if not chosen_fr:
        # Fallback: walk the French clips and stride over them.
        french = []
        for root, dirs, files in os.walk(INPUT):
            root_l = root.lower()
            if "common-voice" not in root_l and "/fr/" not in root_l:
                dirs[:] = []
                continue
            for name in files:
                if name.lower().endswith(".mp3"):
                    french.append(Path(root) / name)
        print("found french=", len(french))
        french = sorted(set(french))
        stride = max(1, len(french) // max(1, LIMIT_FR))
        chosen_fr = french[::stride][:LIMIT_FR]
    print("chosen vctk=", len(chosen_en), "french=", len(chosen_fr))
    return [(p, "en") for p in chosen_en] + [(p, "fr") for p in chosen_fr]


def main() -> int:
    install()
    import numpy as np
    import soundfile as sf
    import librosa
    import torch
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from vocos import Vocos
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
    for idx, (source, lang) in enumerate(files):
        try:
            try:
                wav, sr = sf.read(source, dtype="float32", always_2d=False)
            except Exception:
                wav, sr = librosa.load(str(source), sr=None, mono=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.size < 48000:  # skip clips shorter than 1 s
                continue
            peak = float(np.max(np.abs(wav)))
            if peak > 1:
                wav = wav / peak
            wav = wav[: 48000 * 8]
            uid = f"{PART}{lang}{idx:04d}_" + source.stem.replace(" ", "_").replace("/", "_")
            wav16_path = wav16 / f"{uid}.wav"
            wav16k = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            sf.write(wav16_path, wav16k, 16000)
            manifest.append({"uid": uid, "source": str(source),
                             "lang": lang, "input_rate": sr})
        except Exception as error:
            print("skip", source, repr(error))
    print("converted", len(manifest))

    # BN extraction (one JIT pass over the whole 16k folder).
    run([sys.executable, str(repo / "preprocess/extract_bn_80ms.py"),
         "--input_dir", str(wav16), "--output_dir", str(bns), "--device", "cpu"])

    # xvector + raw 48k mel, with running stats for global normalization.
    total_sum = 0.0
    total_sumsq = 0.0
    total_count = 0
    first_uid = None
    for item_idx, item in enumerate(manifest):
        uid = item["uid"]
        wav, _sr = sf.read(wav16 / f"{uid}.wav", dtype="float32", always_2d=False)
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
        wav48 = wav48[: 48000 * 8]
        peak = float(np.max(np.abs(wav48))) if wav48.size else 0.0
        if peak > 1:
            wav48 = wav48 / peak
        mel = mel_extractor(torch.from_numpy(wav48).unsqueeze(0)).squeeze(0).transpose(0, 1)
        mel = mel.numpy().astype(np.float32)
        np.save(mels / f"{uid}.npy", mel)
        total_sum += float(np.sum(mel, dtype=np.float64))
        total_sumsq += float(np.sum(mel.astype(np.float64) ** 2))
        total_count += mel.size
        if first_uid is None:
            first_uid = uid
        if item_idx < 48 or item_idx % 200 == 0:
            print("features", uid, "bn", np.load(bns / f"{uid}.npy").shape,
                  "mel", mel.shape, item["lang"])

    mean = total_sum / max(1, total_count)
    var = max(1e-12, total_sumsq / max(1, total_count) - mean * mean)
    std = float(np.sqrt(var))
    stats = {
        "sample_rate": 48000,
        "n_fft": 2048,
        "hop_length": 256,
        "n_mels": 128,
        "log": "ln(clamp(mel, min=1e-7))",
        "mean": float(mean),
        "std": std,
    }
    print("mel stats", stats)
    (FEAT / "mel_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (WORK / "mel_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Normalize the stored mel in place so the DiT trains on unit-scale data.
    for path in sorted(mels.glob("*.npy")):
        mel = np.load(path)
        np.save(path, ((mel - mean) / std).astype(np.float32))
    print("mel normalized")

    lines = []
    for item in manifest:
        uid = item["uid"]
        if all([(bns / f"{uid}.npy").exists(),
                (mels / f"{uid}.npy").exists(),
                (xvs / f"{uid}.npy").exists()]):
            lines.append(f"{uid}|{bns / (uid + '.npy')}|{mels / (uid + '.npy')}|{xvs / (uid + '.npy')}")
    list_name = "train.list" if not PART else f"train_part{PART}.list"
    (FEAT / list_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (FEAT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    # Sanity: denormalize and decode one mel with the 48k Vocos.
    if first_uid:
        raw = np.load(mels / f"{first_uid}.npy").astype(np.float32) * std + mean
        vocoder = Vocos.from_pretrained("kittn/vocos-mel-48khz-alpha1").eval()
        with torch.no_grad():
            audio = vocoder.decode(torch.from_numpy(raw.T).unsqueeze(0))
        wav_out = audio.squeeze().cpu().numpy()
        sf.write(WORK / "check_48k.wav", wav_out, 48000)
        print("check wav", wav_out.shape, float(np.max(np.abs(wav_out))))

    with zipfile.ZipFile(WORK / "features.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in FEAT.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(FEAT.parent))
    print("done", len(lines), "lines", WORK / "features.zip")

    # Keep the output mount small: the GPU kernel only needs the zip.
    shutil.rmtree(FEAT, ignore_errors=True)
    shutil.rmtree(wav16, ignore_errors=True)
    shutil.rmtree(repo, ignore_errors=True)
    speaker_path.unlink(missing_ok=True)
    print("cleaned working dirs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
