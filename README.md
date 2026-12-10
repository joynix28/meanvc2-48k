# meanvc2-48k

Research project: a **native 48 kHz MeanVC2 decoder + vocoder**.

This repository is deliberately separate from VoiceMaude. It is not a finished
model. It documents and runs the training experiments on **Kaggle**, not on a
local machine.

## Goal

MeanVC2 currently works at **16 kHz**:

- streaming ASR → BN features at 16 kHz;
- speaker encoder → 256-d timbre vector;
- DiT decoder → 80-bin 16 kHz mel;
- Vocos → 16 kHz waveform;
- VoiceMaude upsamples to 48 kHz, which does not restore 8–24 kHz.

The target is:

- same content encoder and speaker encoder (16 kHz is fine for content/timbre);
- DiT decoder fine-tuned to produce a **48 kHz mel representation**;
- a real **48 kHz vocoder** for that representation;
- ONNX export and Android integration only after quality and RTF are measured.

## Key decision: vocoder first

A 48 kHz vocoder that receives a 16 kHz mel can only invent high frequencies,
so the decoder and the vocoder must share the same mel configuration.

Configuration retained: **128-bin / hop 256 / 48 kHz**, matching the pretrained
`kittn/vocos-mel-48khz-alpha1` (MIT). The DiT output head is widened from 80 to
128 bins and fine-tuned on that representation.

The earlier librosa/Slaney mel was wrong and produced unintelligible audio. The
correct extractor is Vocos' own `MelSpectrogramFeatures` (torchaudio,
power=1, `safe_log`, center padding). Do not use librosa mel defaults.

## Mel convention

Vocos expects **raw log-mel** (`ln(clamp(mel, 1e-7))`). The DiT is trained on a
z-scored version of the same mel for stable flow matching:

- `mel_stats.json` stores `mean`/`std` computed over the training set;
- stored training mel is `(raw - mean) / std`;
- at inference, the DiT output is denormalized with the same stats before
  `Vocos.decode`.

This is an affine transform, so the vocoder input is unchanged.

## Dataset

- English: VCTK 48 kHz, Kaggle dataset `pratt3000/vctk-corpus`.
- French: Common Voice French MP3, Kaggle `nat11n1/common-voice-fr-tts`
  (native 48 kHz MP3 input, decoded and peak-normalized).
- The French selection uses a stride over the sorted clip list, and VCTK uses a
  round-robin over speaker folders, so a run does not take all clips from a few
  speakers.

Feature prep defaults: 800 VCTK + 1600 French utterances, max 8 s each.
Features: BN 40 ms (fastu2pp), 256-d xvector, 128-bin 48 kHz mel, `train.list`.

## Kaggle workflow

Compute runs on Kaggle, never on the development VPS or the user's PC.

Kernels:

1. `sisijsh/meanvc2-48k-prep-cpu` — vocoder/data smoke test, 12 files,
   French + English, 48 kHz WAV output.
2. `sisijsh/meanvc2-48k-features` — BN + xvector + 48 kHz mel, z-score stats.
3. `sisijsh/meanvc2-48k-finetune` — DiT fine-tune from
   `meanvc2_120ms_40ms.safetensors` with `mel_dim=128`; resume support via a
   previous kernel output.
4. `sisijsh/meanvc2-48k-eval` — held-out French/English conversion with the
   fine-tuned DiT and 48 kHz Vocos.
5. `export_onnx.py` — not written yet; export decoder + vocoder for Android.

## Status

- [x] 48 kHz vocoder validation (French + English, native 48 kHz)
- [x] Feature pipeline: BN, xvector, 128-bin mel, train.list
- [x] First DiT fine-tune smoke run on CPU (32 steps, pipeline only)
- [ ] Larger DiT 48 kHz fine-tune (GPU) — queued
- [ ] Held-out audio evaluation
- [ ] ONNX export
- [ ] Android integration and RTF benchmark

Do not claim a 48 kHz model until the held-out audio is measured and listened
to. A 64-file CPU smoke checkpoint is not a model.

## Licenses

- MeanVC2: Apache-2.0.
- Vocos: MIT.
- Pretrained 48 kHz Vocos `kittn/vocos-mel-48khz-alpha1`: MIT.
- VCTK: see the dataset license/terms on Kaggle and the VCTK page.
- Common Voice: CC0.
- No model weights are committed here.

## Notes

- The 16 kHz pretrained weights are loaded with `strict=False`; the two
  mel-width layers (`input_embed.proj`, `proj_out`) are reinitialized for 128
  bins. Everything else is fine-tuned.
- BN is 40 ms and mel hop 256 at 48 kHz is 5.33 ms, so BN is interpolated to
  the exact mel length in the dataset, not multiplied by 4.
- Loss values in the CPU smoke run are large because it used raw (unnormalized)
  mel. The next runs use the z-scored mel.
