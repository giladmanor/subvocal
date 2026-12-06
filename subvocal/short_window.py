"""The short encoder window: one rule for the training, the evaluation, and the Android app.

Whisper always encodes a 30-second window: 3000 mel frames, 1500 encoder positions. Most
sentences are 2 to 6 seconds long. whisper.cpp can encode a shorter window ("audio_ctx").
On the phone, the encoder time is about proportional to the window. But a model that was not
trained for a short window repeats the text (see docs/android/short-window.md).

How whisper.cpp uses audio_ctx (src/whisper.cpp, v1.9.6):

- It computes the log-mel of the audio plus 30 s of zeros. It clamps the values to
  (max - 8) and scales them with (x + 4) / 4. The max comes from all the frames.
- The encoder gets the first 2 * audio_ctx mel frames (hop 160 samples, so 320 samples for
  each encoder position). The two convolutions make audio_ctx positions.
- It adds the first audio_ctx rows of the positional embedding.

The Transformers feature extractor gives the same 3000 frames (the audio padded to 30 s, the same
clamp and scale). Thus the training cuts input_features[:, :2 * audio_ctx] and uses the first
audio_ctx positional embeddings. patch_encoder() lets the Transformers encoder accept this input.

The rule (the app reads MARGIN and BUCKET from model.json, and uses the same formula):

    audio_ctx = min(1500, round_up(ceil(n_samples / 320) + MARGIN, BUCKET))
"""

from __future__ import annotations

import math

SAMPLES_PER_POSITION = 320  # 16 kHz, hop 160, and conv2 has stride 2
MAX_CTX = 1500              # 30 s
MARGIN = 64                 # positions after the end of the audio (1.28 s)
BUCKET = 64                 # round up to a multiple of this value (fewer shapes, a larger margin)


def audio_ctx(n_samples: int, margin: int = MARGIN, bucket: int = BUCKET) -> int:
    """The encoder window for a clip of n_samples at 16 kHz."""
    n = math.ceil(n_samples / SAMPLES_PER_POSITION) + margin
    return min(MAX_CTX, math.ceil(n / bucket) * bucket)


def rule() -> dict:
    """The rule, as it goes into run.json and model.json."""
    return {"samples_per_position": SAMPLES_PER_POSITION, "margin": MARGIN, "bucket": BUCKET,
            "max": MAX_CTX,
            "formula": "min(max, round_up(ceil(n_samples / samples_per_position) + margin, bucket))"}


def cut(features, ctx: int):
    """Cut the mel features (..., 3000) to the first 2 * ctx frames."""
    return features[..., : 2 * ctx]


_patched = False


def patch_encoder() -> None:
    """Let the Transformers WhisperEncoder accept fewer than 3000 mel frames.

    The original forward() stops with a ValueError if the input is not 3000 frames, and adds all
    1500 positional embeddings. This version adds only the first N embeddings, like whisper.cpp.
    With 3000 frames, the result is the same as the original.
    """
    global _patched
    if _patched:
        return
    import torch
    from torch import nn
    from transformers.modeling_outputs import BaseModelOutput
    from transformers.models.whisper import modeling_whisper as mw

    def forward(self, input_features, attention_mask=None, **kwargs):
        n_frames = input_features.shape[-1]
        if n_frames % 2 or n_frames > 2 * self.embed_positions.num_embeddings:
            raise ValueError(f"the mel input must have an even length of 3000 frames or less, not {n_frames}")
        x = nn.functional.gelu(self.conv1(input_features))
        x = nn.functional.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        positions = torch.arange(x.shape[1], device=x.device)
        hidden = x + self.embed_positions(positions)
        hidden = nn.functional.dropout(hidden, p=self.dropout, training=self.training)
        for layer in self.layers:
            if self.training and self.layerdrop > 0.0 and torch.rand([]) < self.layerdrop:
                continue
            hidden = layer(hidden, None)
        return BaseModelOutput(last_hidden_state=self.layer_norm(hidden))

    mw.WhisperEncoder.forward = forward
    _patched = True
