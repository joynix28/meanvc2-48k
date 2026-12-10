# meanvc2-48k

Research project: a **native 48 kHz MeanVC2 decoder + vocoder**.

This repository is deliberately separate from VoiceMaude. It is not a finished
model. It documents and runs the training experiments on **Kaggle GPUs**, not on
a local machine.

## Goal

MeanVC2 currently works at **16 kHz**:

- streaming ASR → BN features at 16 kHz;
- speaker encoder → 256-d timbre vector;
- DiT decoder → 80-bin 16 kHz mel;
- Vocos → 16 kHz waveform;
- the app upsamples to 48 kHz, which does not restore 8–24 kHz.

The target is:

- same content encoder and speaker encoder (16 kHz is fine for content/timbre);
- DiT decoder fine-tuned to produce a **48 kHz mel representation**;
- a real **48 kHz vocoder** trained for that representation;
- ONNX export and Android integration only after quality and RTF are measured.

## Key decision: vocoder first

A 48 kHz vocoder that receives a 16 kHz mel can only invent high frequencies.
So we do not treat the vocoder as a standalone upscaler. The decoder and the
vocoder must share the same mel configuration.

Two candidate configurations are being evaluated:

1. **80-bin / hop 600 / 48 kHz** (matches MeanVC2's existing
   `preConfiged48K`). This keeps the DiT output width at 80 bins and requires
   training a new 48 kHz Vocos on this representation.
2. **128-bin / hop 256 / 48 kHz** (matches the pretrained
   `kittn/vocos-mel-48khz-alpha1`). This requires changing the DiT output head
   to 128 bins and fine-tuning on that representation.

The first experiment validates data, the pretrained 48 kHz vocoder, and mel
extraction. The second trains the DiT.

## Dataset

VCTK 48 kHz, Kaggle dataset `pratt3000/vctk-corpus` (about 11 GB).
VCTK is 48 kHz and multi-speaker; it is suitable for a first experiment, not
for a final French product. A French dataset can replace it later.

## Kaggle workflow

The `kaggle/` directory contains the scripts and metadata used by Kaggle
kernels. Compute runs on Kaggle T4 GPUs, never on the development VPS.

Planned kernels:

1. `prepare_48k.py` — find VCTK 48 kHz files, resample/convert a subset,
   extract mel 128-bin/48 kHz, run the pretrained 48 kHz Vocos, verify output.
2. `train_vocoder.py` — train an 80-bin/48 kHz Vocos (if configuration 1 wins).
3. `finetune_dit.py` — fine-tune the MeanVC2 DiT on the selected 48 kHz mel.
4. `export_onnx.py` — export decoder + vocoder for the Android engine.

Only step 1 is implemented and launched initially. Do not claim a 48 kHz model
until the audio is measured and listened to.

## Status

- [ ] VCTK data smoke test on Kaggle
- [ ] 48 kHz vocoder validation
- [ ] DiT 48 kHz fine-tune
- [ ] ONNX export
- [ ] Android integration and RTF benchmark

## Licenses

- MeanVC2: Apache-2.0.
- Vocos: MIT.
- Pretrained 48 kHz Vocos `kittn/vocos-mel-48khz-alpha1`: MIT.
- VCTK: see the dataset license/terms on Kaggle and the VCTK page.
- No model weights are committed here.

## First Kaggle result (prep kernel)

Kernel: <https://www.kaggle.com/code/sisijsh/meanvc2-48k-prep>

Status: **completed**.

- 12 VCTK 48 kHz WAV files selected under
  `/kaggle/input/.../VCTK-Corpus/wav48`;
- 128-bin mel extracted at 48 kHz;
- pretrained `kittn/vocos-mel-48khz-alpha1` loaded;
- 12 output WAV files generated at 48 kHz;
- manifest: `meanvc2-48k-prep/manifest.json` in the kernel output.

This proves the Kaggle data + 48 kHz vocoder path, not the full MeanVC2
conversion model. The DiT fine-tune and the 48 kHz model export are the next
milestones.
