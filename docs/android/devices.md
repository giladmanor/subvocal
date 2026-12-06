# Android app: target phones and model recommendations

This document records the phones that the app is for, and the models that we recommend for each
phone. See also [plan.md](plan.md), section 4, [v1.md](v1.md), and
[short-window.md](short-window.md).

## Samsung Galaxy A53 5G (current test phone)

The current test phone is a Samsung Galaxy A53 5G (SM-A536E), with Android 16.

| Item | Value |
|------|-------|
| Chip | Exynos 1280 (s5e8825) |
| CPU | 2 Cortex-A78 cores at 2.4 GHz and 6 Cortex-A55 cores at 2.0 GHz, with `asimddp` |
| RAM | 7.2 GB (about 2.8 GB available) |
| Build | `-march=armv8.2-a+dotprod+fp16` |

These values are measurements. The model is `gilad/2026-11-28-165720` (q8_0, 874 MB), with
8 threads on the CPU. For the details, see [v1.md](v1.md), "Measurements", and
[short-window.md](short-window.md), "Speed".

| Step | Measured time |
|------|--------------:|
| Model load in the app | 3.0 s |
| Short window, short sentence (3.1 to 4.4 s of audio), without the load | 3.0 to 3.9 s |
| Short window, clip S262 (12.8 s of audio), without the load | about 8.4 s |
| Encoder, full 30 s window | 21.4 to 41.1 s |
| Full window, short sentence, `whisper-cli`, without the load | 25 to 45 s |

Result: on this phone, only the short window is fast enough for a conversation. Some runs are
2 to 3 times slower than these values. A local LLM correction is not practical on this phone.

## Samsung Galaxy S24+

> **Note:** Most S24+ times in this section are estimates from the chip specifications. They are
> not measurements. Replace them with measured values. The values of the small local LLM
> (DictaLM 3.0 1.7B) are measurements (see "Other models" and [v4.md](v4.md)).

### Chip variants

The S24+ has two chip variants:

| Model number | Chip | Markets |
|--------------|------|---------|
| SM-S926B | Exynos 2400 | Europe, Israel, and most other markets |
| SM-S926U, SM-S926U1, SM-S926W, SM-S9260 | Snapdragon 8 Gen 3 | USA, Canada, and China |

To find the chip, open **Settings > About phone**. Or run this command:

```bash
~/Library/Android/sdk/platform-tools/adb shell getprop ro.soc.model
```

Both variants have these properties:

- 12 GB of RAM.
- A CPU with 1 Cortex-X4 core and 5 Cortex-A720 cores, plus small cores.
- ARMv9 with `i8mm` (the 8-bit integer matrix multiply instructions).

### Build variant

The current build uses `-march=armv8.2-a+dotprod+fp16`. This build runs on the S24+, but it does
not use `i8mm`. Add a second build variant with `i8mm` for these phones. Keep the current variant
for the A53, because the A53 CPU does not have `i8mm`.

### Estimates

| Step | A53 (measured) | S24+ (estimate) |
|------|---------------:|----------------:|
| Whisper, short window, 4 s sentence | 3.7 s | about 1 s (CPU) |
| Whisper, full window, 4 s sentence | 25 to 45 s | about 5 to 8 s (CPU). About 1 s or less (NPU, Snapdragon only). |
| Partial transcript | more than 1.3 s | about 0.3 to 0.5 s |
| VAD and voice filter (ONNX Runtime) | not measured | easy |

The A53 value for the partial transcript is also an estimate from the window size (see
[short-window.md](short-window.md), "The new model on the phone"). On the S24+, the live text
becomes useful.

The NPU is different for each chip variant:

- **Snapdragon:** Qualcomm AI Hub can compile the model for the Hexagon NPU. ExecuTorch with the
  QNN backend is another option.
- **Exynos:** It is hard for a developer to use the NPU. The tools (Samsung Exynos AI Studio and
  the ENN SDK) have limited access. Use the CPU or the GPU.

### Other models

| Model | S24+ (estimate) |
|-------|-----------------|
| Hebrew TTS | Google TTS works. Samsung TTS has no Hebrew voice, so the app selects Google TTS. |
| DictaLM 12B Q4_K_M (7 GB) | Not recommended. It loads in 12 GB, but it needs about 10 to 20 s for each correction. Whisper must also stay in memory. |
| DictaLM 3.0 1.7B Instruct, Q8_0 (1.83 GB), llama.cpp, CPU, 6 threads | **Measured (v4).** Load 1.8 to 3.0 s. Warm-up (235 prompt tokens) 1.6 s. Correction 0.65 to 1.7 s for each sentence (prompt 0.23 to 0.48 s, about 50 to 60 ms for each generated token). App memory (PSS) with Whisper: 4.8 GB. The app uses it (see [v4.md](v4.md)). The Hebrew quality is moderate: 4 good corrections of 9 broken transcripts on the Mac test. |
| Other small local LLM, 2B to 4B, 4-bit (1.5 to 2.5 GB) | Possible. Examples: Gemma 3n or Gemma 3 4B, with llama.cpp or Google AI Edge (MediaPipe LLM Inference or LiteRT). The Hebrew quality is not known. Measure it on a correction test set first. |
| Gemini Nano (AICore, ML Kit GenAI) | Maybe. The S24 series has Gemini Nano for Galaxy AI. Make sure that the S24+ is on the device list of ML Kit GenAI, and that the API supports Hebrew. |

### Recommendations

1. **Transcription.** The short window takes about 1 s on the CPU. The full window gives better
   quality: on the laptop test, the short window added 1.6 points of CER and 1.2 points of WER,
   against the old model with the full window (see [short-window.md](short-window.md), "The gate"). On the S24+, the full window takes about
   5 to 8 s on the CPU, or about 1 s on the Snapdragon NPU. Thus consider the full window again.
   Measure both windows with `android/tools/bench.sh`, and let the user select.
2. **LLM correction.** A small local model fits in memory next to Whisper. The S24+ is the first
   target phone that makes an offline correction possible. But the Claude API or DictaLM on the
   laptop still gives better quality. Keep the order of [plan.md](plan.md): the main path is the
   API or the laptop. The offline fallback is the small local model, after a Hebrew test.
3. **Training.** Do not change the training. The same model file and `model.json` work on the
   S24+. Add only the `i8mm` build variant, and an NPU export for the Snapdragon variant.
4. **First steps when the phone is available:**
   1. Find the chip variant (see "Chip variants").
   2. Build the `i8mm` variant.
   3. Run `android/tools/bench.sh` with the short window and with the full window.
   4. Measure a small LLM. (Done: DictaLM 3.0 1.7B, see [v4.md](v4.md).)
   5. Record the measured values in this document.
