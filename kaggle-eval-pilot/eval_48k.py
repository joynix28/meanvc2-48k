#!/usr/bin/env python3
"""Kaggle GPU: evaluate the fine-tuned 48k MeanVC2 DiT + 48k Vocos.

Mounts the training output (checkpoint) and the feature prep output (mel stats
and train.list), then converts held-out French and English clips to target
voices and writes 48 kHz WAVs.

The DiT is trained on z-scored 128-bin / hop-256 mel; the mel is denormalized
before Vocos, which expects raw log-mel.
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
INPUT = Path("/kaggle/input")
REPO = WORK / "MeanVC2"
EXP_NAME = os.environ.get("EXP_NAME", "meanvc2_48k_pilot")
STEPS = int(os.environ.get("STEPS", "4"))
CHUNK = int(os.environ.get("CHUNK", "12"))
BLOCK = 4


def run(command, cwd=None):
    print("+", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=cwd)


def install():
    run([sys.executable, "-m", "pip", "install", "-q",
         "onnxruntime", "soundfile", "librosa", "vocos", "x-transformers",
         "einops", "ema-pytorch", "torchdiffeq", "prefigure", "omegaconf",
         "safetensors"])


def clone_repo():
    if not REPO.exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ASLP-lab/MeanVC2.git", str(REPO)])


def find_first(pattern: str) -> Path:
    matches = sorted(INPUT.rglob(pattern))
    if not matches:
        raise RuntimeError(f"not found under /kaggle/input: {pattern}")
    return matches[0]


def load_mel_stats() -> dict:
    matches = list(INPUT.rglob("mel_stats.json"))
    if matches:
        return json.loads(matches[0].read_text())
    for zpath in INPUT.rglob("features.zip"):
        try:
            with zipfile.ZipFile(zpath) as archive:
                for name in archive.namelist():
                    if name.endswith("mel_stats.json"):
                        return json.loads(archive.read(name))
        except zipfile.BadZipFile:
            continue
    raise RuntimeError("mel_stats.json not found")


def load_train_stems() -> set[str]:
    zips = list(INPUT.rglob("features.zip"))
    if not zips:
        return set()
    stems = set()
    with zipfile.ZipFile(zips[0]) as archive:
        for name in archive.namelist():
            if name.endswith("/train.list"):
                for line in archive.read(name).decode("utf-8").splitlines():
                    if line.strip():
                        stems.add(Path(line.split("|")[0]).stem)
    return stems


def pick_audio(stems: set[str]):
    vctk = [p for p in sorted(INPUT.rglob("*.wav")) if "wav48" in str(p).lower()]
    french = [p for p in sorted(INPUT.rglob("*.mp3")) if "common-voice" in str(p).lower()]
    used = lambda p: p.stem in stems
    fr_src = next(p for p in french if not used(p))
    fr_tgt = next(p for p in french if not used(p) and p != fr_src)
    en_src = next(p for p in vctk if not used(p) and p.parent.name != "p225")
    en_tgt = next(p for p in vctk if not used(p) and p.parent.name == "p225")
    return {"fr_source": fr_src, "fr_target": fr_tgt,
            "en_source": en_src, "en_target": en_tgt}


def prepare_manifest(stems: set[str]) -> dict:
    picks = pick_audio(stems)
    print("picks", {k: str(v) for k, v in picks.items()})
    (WORK / "picks.json").write_text(json.dumps({k: str(v) for k, v in picks.items()}, indent=2))
    return picks


def read_audio(path: Path):
    import librosa
    import numpy as np
    try:
        import soundfile as sf
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        wav, sr = librosa.load(str(path), sr=None, mono=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), sr


def make_16k(path: Path, out_dir: Path):
    import librosa
    import soundfile as sf
    wav, sr = read_audio(path)
    wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    out = out_dir / (path.stem + ".wav")
    sf.write(out, wav16, 16000)
    return out


def main() -> int:
    install()
    clone_repo()
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "src/infer"))

    import numpy as np
    import torch
    import torch.nn.functional as F
    import soundfile as sf
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from vocos import Vocos
    from src.infer.dit_kvcache import DiT
    from src.model.utils import load_checkpoint

    stats = load_mel_stats()
    stems = load_train_stems()
    picks = prepare_manifest(stems)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device)

    # 128-bin 48 kHz DiT: same config as training, with the wider mel.
    config = json.loads((REPO / "src/config/config_120ms_40ms.json").read_text())
    config["model"]["mel_dim"] = 128
    model = DiT(**config["model"]).to(device)
    ckpt = find_first(f"{EXP_NAME}/model_last.pt")
    print("checkpoint", ckpt)
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = checkpoint.get("ema_model_state_dict") or checkpoint["model_state_dict"]
    state = {k.replace("ema_model.", ""): v for k, v in state.items()
             if k not in ("initted", "step")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("load missing", len(missing), "unexpected", len(unexpected))
    if missing[:5]:
        print("missing sample", missing[:5])
    if unexpected[:5]:
        print("unexpected sample", unexpected[:5])
    model = model.float().eval()

    vocoder = Vocos.from_pretrained("kittn/vocos-mel-48khz-alpha1").to(device).eval()
    speaker_path = WORK / "speaker.int8.onnx"
    shutil.copy(hf_hub_download("kiarina/MeanVC2-ONNX", "speaker/speaker.int8.onnx"),
                speaker_path)
    speaker = ort.InferenceSession(str(speaker_path), providers=["CPUExecutionProvider"])
    bn_ckpt = REPO / "preprocess/ckpts/fastu2pp_80ms.pt"
    bn_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download("ASLP-lab/MeanVC2", "fastu2pp_80ms.pt"), bn_ckpt)

    def xvector(wav16: np.ndarray) -> torch.Tensor:
        emb = speaker.run(None, {"wav": wav16.reshape(1, -1).astype(np.float32)})[0]
        return torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(device)

    def bn_frames(wav16_path: Path) -> np.ndarray:
        tmp = WORK / "bn_one"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        shutil.copy(wav16_path, tmp / wav16_path.name)
        run([sys.executable, str(REPO / "preprocess/extract_bn_80ms.py"),
             "--input_dir", str(tmp), "--output_dir", str(WORK / "bn_out"),
             "--device", "cpu"])
        return np.load(WORK / "bn_out" / (wav16_path.stem + ".npy"))

    def convert(source: Path, target: Path, name: str, steps: int = STEPS) -> dict:
        wav_src, sr_src = read_audio(source)
        wav_tgt, _ = read_audio(target)
        # BN and xvector at 16 kHz.
        src16 = make_16k(source, WORK / "src16")
        tgt16 = make_16k(target, WORK / "tgt16")
        bn = bn_frames(src16)
        spk = xvector(read_audio(tgt16)[0])
        # 48 kHz mel length for Vocos hop 256, center padding.
        src48 = wav_src
        if sr_src != 48000:
            import librosa
            src48 = librosa.resample(wav_src, orig_sr=sr_src, target_sr=48000)
        mel_len = 1 + int(len(src48)) // 256
        bn_t = torch.from_numpy(np.asarray(bn, dtype=np.float32)).unsqueeze(0).transpose(1, 2)
        bn_t = F.interpolate(bn_t, size=mel_len, mode="linear", align_corners=True)
        bn_t = bn_t.transpose(1, 2).to(device)

        torch.manual_seed(0)
        noise = torch.randn(1, mel_len, 128, device=device)
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device)
        collected = []
        kv = None
        offset = 0
        for chunk_id in range((mel_len + CHUNK - 1) // CHUNK):
            start = chunk_id * CHUNK
            mid = min(start + CHUNK, mel_len)
            end = min(mid + BLOCK, mel_len)
            cond = bn_t[:, start:end]
            x = noise[:, start:end]
            for i in range(steps):
                t = timesteps[i]
                r = timesteps[i + 1]
                t_tensor = torch.full((x.size(0),), t, device=device)
                r_tensor = torch.full((x.size(0),), r, device=device)
                with torch.inference_mode():
                    u, kv = model(x, t_tensor, r_tensor, cache=None, cond=cond,
                                  spks=spk, offset=offset, is_inference=True,
                                  kv_cache=kv)
                    x = x - (t - r) * u
            collected.append(x[:, : mid - start])
            offset += mid - start
        mel = torch.cat(collected, dim=1)
        raw = mel * stats["std"] + stats["mean"]
        wav = vocoder.decode(raw.transpose(1, 2).float())
        out = WORK / f"{name}.wav"
        sf.write(out, wav.squeeze().cpu().numpy(), 48000)

        # Reference files for listening: same content source and target voice.
        src_out = WORK / f"{name}_source.wav"
        sf.write(src_out, src48, 48000)
        wav_tgt48, sr_tgt = read_audio(target)
        if sr_tgt != 48000:
            import librosa
            wav_tgt48 = librosa.resample(wav_tgt48, orig_sr=sr_tgt, target_sr=48000)
        tgt_out = WORK / f"{name}_target.wav"
        sf.write(tgt_out, np.asarray(wav_tgt48, dtype=np.float32), 48000)

        return {"name": name, "source": str(source), "target": str(target),
                "seconds": len(src48) / 48000, "out": str(out),
                "peak": float(np.max(np.abs(wav.cpu().numpy())))}

    results = []
    results.append(convert(picks["fr_source"], picks["fr_target"], "fr_to_fr"))
    if STEPS != 1:
        results.append(convert(picks["fr_source"], picks["fr_target"], "fr_to_fr_1step", steps=1))
    results.append(convert(picks["fr_source"], picks["en_target"], "fr_to_en"))
    results.append(convert(picks["en_source"], picks["en_target"], "en_to_en"))
    (WORK / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
