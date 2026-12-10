#!/usr/bin/env python3
"""Kaggle GPU: smoke fine-tune of MeanVC2 DiT on the 48k features.

This is the first real conversion-model training, not a vocoder test.
It uses:
  - features.zip from sisijsh/meanvc2-48k-features;
  - meanvc2_120ms_40ms.safetensors as initialization;
  - mel_dim=128 (48 kHz, hop 256);
  - a few epochs only; quality is expected to be low, this validates the path.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO = WORK / "MeanVC2"
FEATURES = WORK / "features"


def run(command, cwd=None):
    print("+", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=cwd)


def install():
    run([sys.executable, "-m", "pip", "install", "-q",
         "accelerate", "einops", "ema-pytorch", "x-transformers",
         "torchdiffeq", "prefigure", "safetensors", "wandb",
         "omegaconf", "soundfile", "librosa", "soxr", "pyworld"])


def extract_features():
    if FEATURES.exists():
        return
    candidates = list(INPUT.rglob("features.zip"))
    if not candidates:
        raise RuntimeError("features.zip not found in /kaggle/input")
    with zipfile.ZipFile(candidates[0]) as archive:
        archive.extractall(WORK)
    if not (FEATURES / "train.list").is_file():
        raise RuntimeError("features/train.list missing after unzip")
    print("features lines:", len((FEATURES / "train.list").read_text().splitlines()))


def clone_repo():
    if not REPO.exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ASLP-lab/MeanVC2.git", str(REPO)])


def patch_sources():
    # Align BN to the actual mel length instead of assuming 10 ms.
    dataset = REPO / "src/dataset/npy_dataset.py"
    text = dataset.read_text()
    old = """        bn = torch.from_numpy(np.load(sample["bn"])).float()          # (T_bn, 256)
        bn = bn.unsqueeze(0).transpose(1, 2)                          # (1, 256, T_bn)
        bn = F.interpolate(bn, size=int(bn.shape[2] * 4),
                           mode='linear', align_corners=True)         # (1, 256, T_bn*4)
        bn = bn.transpose(1, 2).squeeze(0)                            # (T_bn*4, 256)
        features["bn"] = bn

        # Load mel (10ms rate, same frame rate as interpolated BN)
        mel = torch.from_numpy(np.load(sample["mel"])).float()        # (T_mel, 80)
        features["mel"] = mel"""
    new = """        mel = torch.from_numpy(np.load(sample["mel"])).float()        # (T_mel, 128)
        features["mel"] = mel
        mel_len = mel.shape[0]

        # BN is 40 ms; resample it to the actual mel frame count. This
        # keeps BN and mel aligned for 48 kHz / hop 256.
        bn = torch.from_numpy(np.load(sample["bn"])).float()          # (T_bn, 256)
        bn = bn.unsqueeze(0).transpose(1, 2)                          # (1, 256, T_bn)
        bn = F.interpolate(bn, size=mel_len,
                           mode='linear', align_corners=True)         # (1, 256, T_mel)
        bn = bn.transpose(1, 2).squeeze(0)                            # (T_mel, 256)
        features["bn"] = bn"""
    if old not in text:
        raise RuntimeError("NpyDataset pattern not found")
    dataset.write_text(text.replace(old, new, 1))

    # 128 mel bins for the 48 kHz Vocos representation.
    config = REPO / "src/config/config_120ms_40ms.json"
    import json
    data = json.loads(config.read_text())
    data["model"]["mel_dim"] = 128
    config.write_text(json.dumps(data, indent=4))

    # The validation evaluator pulls jiwer, funasr and zhon at import time.
    # This smoke fine-tune does not run validation (step < 10000), so stub
    # those imports instead of installing the whole evaluation stack.
    trainer = REPO / "src/model/trainer.py"
    trainer_text = trainer.read_text()
    trainer_text = trainer_text.replace("from src.eval.verification import init_model\n", "")
    trainer_text = trainer_text.replace("from src.eval.cer import process_one, load_zh_model\n", "")
    trainer_text = trainer_text.replace("import zhconv\n", "")
    stubs = (
        "\n"
        "def init_model(*args, **kwargs):\n"
        "    raise RuntimeError('validation disabled in smoke training')\n\n"
        "def process_one(*args, **kwargs):\n"
        "    raise RuntimeError('validation disabled in smoke training')\n\n"
        "def load_zh_model(*args, **kwargs):\n"
        "    raise RuntimeError('validation disabled in smoke training')\n"
    )
    trainer_text = trainer_text.replace(
        "from __future__ import annotations\n",
        "from __future__ import annotations\n" + stubs,
        1,
    )
    trainer.write_text(trainer_text)

    # Load the 16 kHz pretrained weights; the two mel-width layers are
    # intentionally reinitialized (80 -> 128 bins).
    train = REPO / "src/train/train.py"
    text = train.read_text()
    needle = '    model = DiT(**model_config["model"])\n'
    patch = '''    model = DiT(**model_config["model"])
    pretrained = os.environ.get("PRETRAINED_CKPT", "")
    if pretrained:
        from safetensors.torch import load_file
        weights = load_file(pretrained)
        # Mel-width layers change 80 -> 128 bins; reinitialize them instead
        # of letting PyTorch raise a size-mismatch error.
        skip = {"input_embed.proj.weight", "proj_out.weight", "proj_out.bias"}
        filtered = {k: v for k, v in weights.items() if k not in skip}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        print("pretrained loaded; missing", len(missing), "unexpected", len(unexpected),
              "skipped", sorted(skip))
'''
    if needle not in text:
        raise RuntimeError("train.py model creation pattern not found")
    train.write_text(text.replace(needle, patch, 1))


def fetch_pretrained() -> str:
    from huggingface_hub import hf_hub_download
    target = REPO / "ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        shutil.copy(
            hf_hub_download("ASLP-lab/MeanVC2", "meanvc2_120ms_40ms.safetensors"),
            target,
        )
    return str(target)


def main() -> int:
    install()
    extract_features()
    clone_repo()
    patch_sources()
    pretrained = fetch_pretrained()
    os.environ["PRETRAINED_CKPT"] = pretrained
    os.environ["WANDB_MODE"] = "offline"
    os.environ["PYTHONPATH"] = str(REPO) + ":" + os.environ.get("PYTHONPATH", "")

    # Small but real fine-tune. 64 utterances, 12-frame chunks, 128-bin mel.
    command = [
        "accelerate", "launch",
        "--num_processes", "1",
        "--num_machines", "1",
        "--mixed_precision", "no",
        "--main_process_port", "29500",
        str(REPO / "src/train/train.py"),
        "--model-config", str(REPO / "src/config/config_120ms_40ms.json"),
        "--dataset-path", str(FEATURES / "train.list"),
        "--feature-list", "bn mel xvector",
        "--additional-feature-list", "inputs_length",
        "--feature-pad-values", "0. -1.0 0.",
        "--batch-size", os.environ.get("BATCH_SIZE", "4"),
        "--max-len", os.environ.get("MAX_LEN", "500"),
        "--epochs", os.environ.get("EPOCHS", "12"),
        "--learning-rate", os.environ.get("LR", "1e-4"),
        "--num-warmup-updates", "10",
        "--save-per-updates", "25",
        "--last-per-steps", "25",
        "--grad-accumulation-steps", "1",
        "--max-grad-norm", "1.0",
        "--num-workers", "2",
        "--flow-ratio", "0.75",
        "--cfg-ratio", "0.2",
        "--cfg-scale", "2.0",
        "--cfg-strength", "2.0",
        "--p", "0.5",
        "--steps", "1",
        "--chunk-size", "12",
        "--block-size", "4",
        "--resumable-with-seed", "666",
        "--reset-lr", "0",
        "--grad-ckpt", "0",
        "--exp-name", "meanvc2_48k_smoke",
        "--result-dir", str(WORK / "results"),
    ]
    run(command, cwd=REPO)
    checkpoint_dir = REPO / "ckpts/vc/meanvc2_48k_smoke"
    print("checkpoint dir:", checkpoint_dir)
    if checkpoint_dir.exists():
        shutil.copytree(checkpoint_dir, WORK / "meanvc2_48k_smoke", dirs_exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
