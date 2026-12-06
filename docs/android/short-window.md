# Android app: the short encoder window

The phone is too slow for the full Whisper window. This document records how we trained the
short window into the LoRA, so that the app can use it for the final transcript. See also
[v1.md](v1.md) and [plan.md](plan.md), section 4.

## The problem

Whisper always encodes a 30-second window (1500 encoder positions). Most sentences of the user
are 2 to 6 seconds long. On the test phone (Samsung Galaxy A53), the encoder of the full window
takes 24 to 41 seconds.

whisper.cpp can encode a shorter window (`audio_ctx`). The encoder time is then about
proportional to the window. But a model that was not trained for a short window does not stop
at the end of the audio. It repeats the sentence two or three times.

## How whisper.cpp uses audio_ctx

We read `src/whisper.cpp` of whisper.cpp v1.9.6:

1. It computes the log-mel spectrogram of the audio plus 30 seconds of zeros. It clamps the
   values to (max - 8) and scales them with (x + 4) / 4. The max comes from all the frames.
2. The encoder gets the first `2 * audio_ctx` mel frames. The hop is 160 samples, and the second
   convolution has a stride of 2. Thus one encoder position is 320 samples (20 ms).
3. It adds the first `audio_ctx` rows of the positional embedding.

The Transformers feature extractor gives the same 3000 frames: it pads the audio to 30 seconds,
and it uses the same clamp and scale. Thus the training cuts `input_features[:, :2 * audio_ctx]`,
and the encoder adds the first `audio_ctx` positional embeddings. `patch_encoder()` in
`subvocal/short_window.py` lets the Transformers encoder accept this input. With 3000 frames,
the patched encoder gives the same output as the original encoder (maximum difference 0.0).

## The rule

One rule, in `subvocal/short_window.py`, sets the window:

```
audio_ctx = min(1500, round_up(ceil(n_samples / 320) + 64, 64))
```

- The margin of 64 positions (1.28 s) gives the model some silence after the speech.
- The bucket of 64 positions gives fewer different shapes. It also adds up to 63 more positions.
- Example: S043 has 4.1 s of audio (65,440 samples). The window is 320 positions (6.4 s).

The training, the evaluation (`subvocal/eval_ggml.py`), and the app (`ShortWindow` in
`ModelInfo.kt`) use the same rule. The export writes the values to `model.json`, and the app
reads them from this file. A unit test (`ShortWindowTest`) compares the Kotlin values with the
Python values.

## The training

The new option `--short-window` of `subvocal/train.py` does these steps:

- For each training clip, it selects a window. 80% of the clips get the short window with a
  random margin of 32 to 160 positions, rounded up to 64. 20% keep the full window
  (`--full-share 0.2`). The random margin makes the model robust. The full windows keep the
  ability of the model for the full window.
- The validation loss uses the exact rule of the app (margin 64). The script keeps the epoch with
  the lowest validation loss.
- The order of the clips is the same as in a normal run. The window has its own random generator.

The default behavior of `train.py` did not change. These options are also new: `--ffn` (LoRA also
on `fc1` and `fc2`) and `--no-measure` (no CTranslate2 conversion and no faster-whisper measurement).

Run `gilad/2026-11-28-165720`:

| Item | Value |
|------|-------|
| Base model | `ivrit-ai/whisper-large-v3-turbo` (not the old run) |
| Sessions | `gilad-2026-11-23-092316`, `gilad-2026-11-23-073603`, `gilad-2026-11-23-070932` |
| Data | 164 training clips (5.9 minutes, with the word clips), 7 validation clips, 34 test clips |
| LoRA | `r=32`, `lora_alpha=64`, on `q_proj`, `k_proj`, `v_proj`, `out_proj` of the encoder and the decoder |
| Training | 5 epochs, learning rate 5e-4, batch 4, about 11 minutes on the M1 Max |
| Validation loss | 0.634 before the training. Best: 0.0103 at epoch 4. |

The commands:

```bash
.venv/bin/python -c "from subvocal import train as t; t.train('gilad', 5, 5e-4, 32, 4, True, \
  short_window=True, sessions=['gilad-2026-11-23-092316', 'gilad-2026-11-23-073603', \
  'gilad-2026-11-23-070932'], measure_run=False)"
.venv/bin/python -m subvocal.export_ggml --speaker gilad --run 2026-11-28-165720
.venv/bin/python -m subvocal.eval_ggml --speaker gilad --run 2026-11-28-165720 --final-window short
```

With the command line, `--short-window --no-measure --sessions ...` does the same. But `--sessions`
also saves the sessions in `data/settings.json`.

> **Note:** The data is not the same as in the old run `2026-11-23-132503` (158, 13, and 36 clips).
> The commit c1a09a8 changed `collect()`. The validation set now has only sentences. The clips
> S109 and S250 are now silent clips (peak below 0.02), and they are not in the test set. For a
> fair comparison, we measured the old model again on the same 34 test clips.

## The evaluation

`subvocal/eval_ggml.py` measures the ggml model in the phone runtime. The tool
`android/tools/eval/eval_ggml.cpp` uses the same whisper.cpp parameters as the app: greedy
decoding, language `he`, no context, no timestamps, and only the CPU. The score is `train.score()`:
the text is normalized, and the number format does not count. A "repeat" is a transcript with a
repeated 3-word sequence, or with more than 1.5 times the words of the reference.

The modes:

- **full:** the full window (1500 positions).
- **short:** the window of the rule, with no token limit.
- **short-limit:** the window of the rule, and a token limit of 10 tokens for each second plus 16.
  The training texts have at most 5.9 tokens for each second, so the limit does not cut a correct
  sentence.

The results on the laptop (q8_0, CPU, 8 threads):

| Model | Window | Test CER | Test WER | Test repeats | Val CER | Val WER | Mean time for each clip |
|-------|--------|---------:|---------:|-------------:|--------:|--------:|------------------------:|
| (c) Old run `2026-11-23-132503` | full | 1.7% | 6.7% | 0 / 34 | 0.6% | 2.8% | 2.34 s |
| Old run | short | 50.1% | 54.5% | 14 / 34 | 58.6% | 63.9% | 0.40 s |
| Old run | short-limit | 50.1% | 54.5% | 14 / 34 | 58.6% | 63.9% | 0.40 s |
| (b) New run `2026-11-28-165720` | full | 2.8% | 6.7% | 0 / 34 | 0.0% | 0.0% | 2.43 s |
| (a) New run | short | 3.3% | 7.9% | 0 / 34 | 0.0% | 0.0% | 0.39 s |
| New run | short-limit | 3.3% | 7.9% | 0 / 34 | 0.0% | 0.0% | 0.37 s |

The earlier values for the old run (CER 6.0%, WER 11.1% for the full window, 80.9% and 87.4% for
the short window) are from `whisper-cli`. That test used beam search, 36 clips with S109 and S250,
and no number normalization.

### The gate

The gate: with the short window, the new model must be at or near the full window.

- On the same new model, the short window is 0.5 points worse in CER and 1.2 points worse in WER.
- Against the old model with the full window, the short window is 1.6 points worse in CER and
  1.2 points worse in WER.
- The differences come from 4 to 5 of the 34 clips. Most of them are one letter
  ("הטלוויזה", "ופיתרויות", "קוסקוסה"). The clip S262 ("ז׳ני קנתה עגילי ביז׳ו") is hard for both
  new runs.
- With 34 clips, one word is about 0.4 points of WER. A difference of about 1 point is noise.
  The CER difference to the old model (1.6 points) is at the upper edge of the noise.
- The short window has no repeats.

Decision: the gate passes. The app uses the short window for the final transcript of this model.
The hand test of the user decides if the quality is sufficient.

The validation set has only 7 clips, and both windows have 0% errors on it. Thus the validation
set cannot separate settings. We trained only one setting, and we did not use the test set to
select it. More recordings make a better validation set (see [plan.md](plan.md), section 8).

## The app

- `deploy.sh` pushes `model.json` from the folder of the model. If the folder has no
  `model.json`, the script removes the old file on the phone.
- The app reads `model.json` (`ModelInfo.kt`). If `final_window` is `short`, the final run uses
  the rule and the token limit (10 tokens for each second plus 16). Else it uses the full window.
- Partial runs use the rule of `model.json`. A model without the file keeps the old partial
  window (audio length plus 64 positions).
- The timing line on the screen shows the window: "חלון קצר" (short) or "חלון מלא" (full).
  logcat shows `audio_ctx` for each final run.

## Speed

| Device | S043, full window | S043, short window (320) |
|--------|------------------:|-------------------------:|
| Laptop, CPU, 8 threads (mean for each test clip) | 2.43 s | 0.39 s |
| Emulator, 4 cores, `whisper-cli`, greedy, without the load | 5.6 s | 0.96 s |
| Samsung Galaxy A53, 8 threads, encoder only (old model, same size) | 25.7 s and 41.1 s | 3.7 s |
| Samsung Galaxy A53, 8 threads, new model, encoder only | 21.4 s (`whisper-bench`) | 3.2 to 3.3 s |

### The new model on the phone

We measured the new model on the Samsung Galaxy A53 with `whisper-cli` (greedy decoding,
8 threads, the short window of the rule). The time "without the load" is the full time minus the
model load. The app loads the model one time, when it starts.

| Clip | Audio | Window | Encoder | Decoder | Without the load | Transcript |
|------|------:|-------:|--------:|--------:|-----------------:|------------|
| S098 | 3.1 s | 256 | 2.7 s | 0.2 s | 3.0 s | תשטוף את הכלים אחרי האוכל. |
| S049 | 3.5 s | 256 | 2.6 s (one run: 9.1 s) | 0.3 s | about 3.0 s | שכחתי את המשקפיים על השולחן. |
| S043 | 4.1 s | 320 | 3.2 to 3.3 s | 0.4 s | 3.7 to 3.8 s | קבעתי תור לקלינאי תקשורת ביום שלישי. |
| S149 | 4.4 s | 320 | 3.4 s | 0.4 s | 3.9 s | הטלוויזה לא נדלקת, אולי השלט מקולקל. |
| S262 (the longest test clip) | 12.8 s | 704 | 7.9 s (one run: 10.9 s) | 0.4 s (one run: 11.0 s) | about 8.4 s | ג׳נטה הגילים ביז׳ו בשוק. |

- The transcripts are the same as on the laptop. S262 has errors with both windows (see "The gate").
- For a short sentence (3 to 5 seconds), the final transcript takes about 3 to 4 seconds. With the
  full window it took 25 to 45 seconds.
- The encoder time is about proportional to the window: about 10 ms for each position.
- We ran the clips in sequence, and S043 again at the end. The last S043 run (3.2 s) was as fast as
  the first one. Thus we saw no steady effect of the heat in these short runs. But some runs are
  2 to 3 times slower (S049 9.1 s, S262 10.9 s, and a decoder of 646 ms for each token). A second
  run of the same clip had a normal time. Other work on the phone is a probable cause.
- After the long `whisper-bench` run (about 1 minute of full load), the next run was also slow
  (S098: 9.0 s of encoder, against 2.7 s later).
- The partial preview uses the same rule. For 1 to 2 seconds of audio the window is 128 to 192
  positions, thus about 1.3 to 2 seconds. We did not measure it in the app, because the phone was
  locked during the test.

In the app on the phone, logcat showed:

```
model load: whisper.bin, 874 MB, 2967 ms, ok=true
model info: run=gilad/2026-11-28-165720, finalShort=true, window=ShortWindow(samplesPerPosition=320, margin=64, bucket=64, max=1500)
tts: READY, engine=com.google.android.tts
```
