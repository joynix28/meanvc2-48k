#!/usr/bin/env python3
"""Kaggle: train a 48 kHz / 80-bin Vocos for MeanVC2.

Smoke mode: STEPS=30. Full mode: set STEPS (e.g. 30000) in the kernel.
The feature layout matches MeanVC2's 48k plan: n_fft 2048, hop 480,
win 2048, 80 mel bins, fmin 0, fmax 24000, center padding.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
VOCOS_REPO = WORK / "vocos-src"
INPUT = Path("/kaggle/input")
STEPS = int(os.environ.get("STEPS", "30"))
BATCH = int(os.environ.get("BATCH", "8"))
LIMIT = int(os.environ.get("LIMIT", "0"))  # 0 = all VCTK wav48


def run(command, **kwargs):
    print("+", " ".join(map(str, command)))
    subprocess.run(command, check=True, **kwargs)


def install():
    run([sys.executable, "-m", "pip", "install", "-q",
         "pytorch-lightning", "transformers", "torchaudio", "tensorboard"])


def prepare_vocos():
    if not VOCOS_REPO.exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/gemelo-ai/vocos.git", str(VOCOS_REPO)])
    run([sys.executable, "-m", "pip", "install", "-q",
         "-r", str(VOCOS_REPO / "requirements-train.txt")])
    sys.path.insert(0, str(VOCOS_REPO))


def find_vctk() -> list[Path]:
    files = sorted(INPUT.rglob("*.wav"))
    files = [p for p in files if "wav48" in str(p).lower()]
    if not files:
        files = sorted(INPUT.rglob("*.wav"))
    if not files:
        raise RuntimeError("no WAV found in /kaggle/input")
    return files[:LIMIT] if LIMIT > 0 else files


def main() -> int:
    install()
    prepare_vocos()
    import torch
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger
    from vocos.heads import ISTFTHead
    from vocos.models import VocosBackbone
    from vocos.feature_extractors import MelSpectrogramFeatures
    from vocos.experiment import VocosExp
    from vocos.dataset import VocosDataModule, DataConfig

    files = find_vctk()
    print("VCTK files:", len(files))
    if len(files) < 10:
        raise RuntimeError("not enough audio files")
    split = max(1, int(len(files) * 0.9))
    train_list = WORK / "train.list"
    val_list = WORK / "val.list"
    train_list.write_text("\n".join(map(str, files[:split])), encoding="utf-8")
    val_list.write_text("\n".join(map(str, files[split:])), encoding="utf-8")

    sample_rate = 48_000
    n_fft = 2048
    hop = 480
    win = 2048
    n_mels = 80

    data = VocosDataModule(
        train_params=DataConfig(str(train_list), sample_rate, sample_rate, BATCH, 4),
        val_params=DataConfig(str(val_list), sample_rate, sample_rate, 4, 2),
    )
    model = VocosExp(
        feature_extractor=MelSpectrogramFeatures(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop,
            n_mels=n_mels, padding="center",
        ),
        backbone=VocosBackbone(
            input_channels=n_mels, dim=512, intermediate_dim=1536, num_layers=8,
        ),
        head=ISTFTHead(dim=512, n_fft=n_fft, hop_length=hop, padding="center"),
        sample_rate=sample_rate,
        initial_learning_rate=2e-4,
        num_warmup_steps=200,
        mel_loss_coeff=15.0,
        mrd_loss_coeff=0.1,
        evaluate_utmos=False,
        evaluate_pesq=False,
        evaluate_periodicty=False,
    )

    checkpoint = ModelCheckpoint(
        dirpath=str(WORK / "checkpoints"),
        filename="vocos48k-{step}",
        save_last=True,
        save_top_k=1,
        every_n_train_steps=1000,
    )
    logger = TensorBoardLogger(str(WORK / "logs"), name="vocos48k")
    trainer = Trainer(
        max_steps=STEPS,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="32",
        logger=logger,
        callbacks=[checkpoint],
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        enable_progress_bar=True,
    )
    print("starting training; steps=", STEPS)
    trainer.fit(model=model, datamodule=data)
    print("checkpoints:", list((WORK / "checkpoints").glob("*")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
