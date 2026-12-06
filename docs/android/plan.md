# Android app: design plan

This document records the design discussion about an Android app for Subvocal. The app is for
one user. All the recordings belong to this person.

For the scope of the first version, see [v1.md](v1.md). For the second version (Repeat, Correct
with two recordings and no LLM, and preset sentences), see [v2.md](v2.md).

## 1. Review of the current model

The latest training run is `data/models/gilad/2026-11-23-132503`.

| Item | Value |
|------|-------|
| Base model | `ivrit-ai/whisper-large-v3-turbo` |
| Training data | 158 clips, 5.73 minutes |
| Method | LoRA, `r=32`, `lora_alpha=64`, on `q_proj`, `k_proj`, `v_proj`, `out_proj` of the encoder and the decoder |
| Training | 5 epochs, learning rate 5e-4, batch 4 |

The results:

| Set | Clips | Base WER | Base CER | Tuned WER | Tuned CER |
|-----|------:|---------:|---------:|----------:|----------:|
| Test | 36 | 11.6% | 7.4% | 12.2% | 6.9% |
| Validation | 13 | 24.1% | 21.1% | 3.7% | 0.9% |

The findings:

- On the test set, the tuned model is almost the same as the base model. The WER is a little
  worse, and the CER is a little better.
- The validation result is too optimistic. The training uses the validation set to select the
  checkpoint. The large difference between the validation set and the test set shows probable
  overfitting.
- On the test clip S109, the base model wrote "תודה רבה". This text is a known hallucination
  of Whisper. The tuned model wrote "המילה היא הרבה זמן". The tuned model learned the carrier
  phrase of the word test ("המילה היא").
- `subvocal/train.py` exports only the CTranslate2 format. Android needs a different format
  (see section 4).
- The session logic (sentence selection, diagnosis, voice filter) is Python code. Thus we must
  port it, or keep it on the laptop.
- The app has one user. Thus the app does not need the speaker selection. The session selection
  must stay, because a session can contain other voices (for example, a person who explains the
  recording).

## 2. Training on the phone

Training on the phone is not a reasonable option:

- The compute on a phone is about 10 to 50 times slower than the M1 Max with MPS.
- The fp32 weights of the model need about 3.2 GB. The activations need more memory.
- A long training run makes the phone hot and empties the battery.
- `peft` and the evaluation tools are not available on Android.
- The training runs are infrequent. The laptop can do them.

Decision: the phone does only the recording and the inference. The laptop does the training.

## 3. Architecture

### Trainer service on the laptop

A trainer service runs on the laptop. It is a Python service (FastAPI). It uses the code that is
in `subvocal/` now.

| Endpoint | Function |
|----------|----------|
| `POST /sessions` | The phone sends a recorded session. |
| `GET /plan` | The phone gets the next sentence list. |
| `POST /train` | Start a training run. |
| `GET /bundles/latest` | The phone gets the latest model bundle. |

### Model bundle

The service makes a versioned model bundle. The bundle contains these files:

- the merged Whisper model in the phone format;
- the voice print of the speaker and its threshold;
- the context file for the LLM correction;
- `manifest.json`.

The `manifest.json` file contains:

- the base model and the run ID;
- the test WER and the test CER;
- the SHA-256 of each file;
- the minimum app version.

### Quality gate

1. Export the model to the phone format.
2. Evaluate the exported model with the phone runtime, not with the training runtime.
3. Activate the new bundle only if the test CER is better than the CER of the current bundle.
4. Keep the previous bundle on the phone for a rollback.

### Transport

- Pair the phone and the laptop with a QR code. The QR code contains a shared key.
- Connect over the home Wi-Fi or over Tailscale.
- Do not put unencrypted recordings in a public cloud.

### Optional cloud trainer

A cloud GPU trainer (Modal or RunPod, with an L4 or an A10 GPU) is an option. It is necessary for
`whisper-large-v3` or for QLoRA, because `bitsandbytes` does not support Apple Silicon.

## 4. Models on the phone

| Model | On the laptop | On the phone |
|-------|---------------|--------------|
| Silero VAD | ONNX | The same model, with ONNX Runtime Android. |
| Voice filter (WeSpeaker ECAPA-TDNN) | ONNX | The same model, with ONNX Runtime Android. |
| Whisper turbo + LoRA | CTranslate2 (faster-whisper) | The same model: merged, converted to ggml, quantized to `q8_0`, run with whisper.cpp through the NDK. |
| DictaLM 3.0 12B (correction) | llama.cpp, Q4_K_M, about 7 GB | Not practical. See below. |
| TTS | macOS `say`, voice Carmit | Android `TextToSpeech`, he-IL. See below. |
| phonikud | ONNX | Not on the phone. It stays on the laptop. |

For the target phones and the model recommendations for each phone (Galaxy A53, Galaxy S24+), see
[devices.md](devices.md).

### Whisper speed

The main risk is the speed of Whisper on the phone. The turbo model has the full encoder of
large-v3 (32 layers), and the encoder always processes a 30-second window.

- Measure the speed with `whisper-bench` of whisper.cpp on the real phone.
- If the speed is not sufficient, use the NPU (Qualcomm AI Hub, or ExecuTorch with the QNN backend).
- Another option: train a shorter `audio_ctx` into the LoRA. A shorter window makes the encoder
  faster. The model must learn the shorter window, because a short window without training gives
  bad results (see [v1.md](v1.md), "Measurements"). Status: done in the run
  `gilad/2026-11-28-165720`. See [short-window.md](short-window.md).
- Do not change to a smaller Whisper model. The large encoder is necessary for impaired speech.

### LLM correction

DictaLM 12B Q4_K_M (7 GB) is not practical on the phone. The estimate is 10 to 30 seconds for each
correction. These are the options:

1. Run DictaLM on the laptop. The phone sends the text over the LAN or Tailscale.
2. Use the Claude API (Haiku 5.5). Only the text leaves the phone. The audio stays on the phone.
3. Do no correction when the phone is offline.
4. Use a small model on the phone only after a measurement shows that it helps.

Before a choice, build an evaluation set for the correction step. Without it, we cannot compare
the options.

Version 2 ([v2.md](v2.md)) adds a correction without an LLM: the user says the sentence again,
and the app selects the text that agrees best with both recordings. The app keeps a log of each
correction (text only). This log is data for a future LLM step.

### Text to speech

- The macOS `say` command is not available on Android.
- Use Android `TextToSpeech` with the he-IL voice of Google.
- Keep the geresh fix for ג׳, ז׳, and צ׳ (`for_speech()` in `subvocal/trial.py`).
- Optional: Piper with phonikud through sherpa-onnx.

## 5. Language and tools

| Part | Choice |
|------|--------|
| App | Kotlin and Jetpack Compose |
| Audio | `AudioRecord`, 16 kHz, mono |
| Whisper | whisper.cpp through the NDK and JNI |
| VAD and voice filter | ONNX Runtime Android |
| Trainer | Python (the current code) |

Other options that we examined:

- **Flutter and React Native:** no. The app needs native audio and native inference. A
  cross-platform layer adds work and gives no value for one Android user.
- **Rust:** optional, for a shared inference core (`whisper-rs`, `ort`, `cargo-ndk`, `uniffi`).
  It is worth the work only for a later iOS app, or if the JNI code becomes large.
- **goose (the agent of Block):** not useful in the app. It can help only as a development assistant.
- **Go:** no.

## 6. On-device models from the phone vendors (2024 and later)

| Model or service | Use for Subvocal |
|------------------|------------------|
| Gemini Nano (AICore, ML Kit GenAI), on Pixel 8 and later and Galaxy S24 and later | Possible for the correction. The Hebrew support is not certain. Check it first. |
| Gemma 3n and Gemma 3 (Google AI Edge) | Possible offline fallback for the correction, after a Hebrew test. |
| Android on-device `SpeechRecognizer` | Not useful. It is not possible to fine-tune it. |
| Google Hebrew TTS | Yes. Version 1 uses it. |
| NPU | Yes, for the speed of Whisper. |
| Project Relate (Google) | Not useful. It supports only English, and it has no API. |

## 7. Subscriptions and APIs

The user has subscriptions to Gemini, ChatGPT, Grok, and Claude Pro.

- A subscription does not give API access.
- These apps have no public interface that another app can use.
- Do not automate a session of these apps. This is against the terms of service.

The options:

- Use a paid API key.
- Gemini has a free tier. **Caution:** the free tier can use the prompts for training. The
  transcripts are medical text. Do not send them to the free tier.
- Gemini Nano on the phone is free.
- DictaLM on the laptop is free.

Recommendation: use a paid API key as the main path. Use an on-device model as the offline fallback.

## 8. Recommended order

1. Fix the training recipe, and record more data.
2. Measure whisper.cpp on the phone (`android/tools/bench.sh`).
3. Add the ggml export and an evaluation of the phone format to `train.py`.
4. Build the Kotlin app.
5. Add the trainer service and the sync.

Status: version 1 of the app ([v1.md](v1.md)) does a part of steps 2, 3, and 4. The short
encoder window ([short-window.md](short-window.md)) adds `--short-window` to `train.py`, and an
evaluation of the phone format (`subvocal/eval_ggml.py`). The export is a
separate script (`subvocal/export_ggml.py`). `train.py` does not call it yet.
