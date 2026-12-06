"""Measure a ggml model with whisper.cpp and the parameters of the Android app.

This is the evaluation of the phone format with the phone runtime. The tool
android/tools/eval/eval_ggml.cpp uses the same whisper.cpp parameters as the app (greedy decoding,
language "he", no context, no timestamps), and only the CPU. This script builds the tool one time,
transcribes the test set and the validation set, and computes WER and CER with train.score().

Modes:

- full:        the full 30-second window (audio_ctx = 0).
- short:       the short window of subvocal/short_window.py, with no token limit.
- short-limit: the short window, and a token limit (see token_limit()).

Usage:

    python -m subvocal.eval_ggml --speaker gilad --run 2026-11-28-170000
    python -m subvocal.eval_ggml --speaker gilad --run 2026-11-23-132503 --modes full --no-write

The script writes the result to run.json ("eval_ggml") and to ggml/model.json, which the deploy
script pushes to the phone. The app uses the short window only if model.json has
"final_window": "short". Use --final-window short to set it. The gate: the test CER and WER of
the short window must be at or near the values of the full window.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from . import settings, short_window as sw
from .export_ggml import CACHE, cmake_build
from .phonetics import REPO_ROOT
from .train import collect, score, split_validation

EVAL_SRC = REPO_ROOT / "android" / "tools" / "eval"
EVAL_BUILD = CACHE / "eval-build"
MODES = ("full", "short", "short-limit")


def token_limit(n_samples: int) -> int:
    """The token limit of the mode short-limit: 10 tokens for each second, plus 16."""
    return n_samples // 1600 + 16


def tool() -> Path:
    exe = EVAL_BUILD / "eval_ggml"
    src = EVAL_SRC / "eval_ggml.cpp"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        cmake_build(EVAL_SRC, EVAL_BUILD, "eval_ggml")
    return exe


def has_repeat(ref: str, hyp: str) -> bool:
    """True if the transcript repeats a part of the text, or is much longer than the reference."""
    words = hyp.split()
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return len(grams) != len(set(grams)) or len(words) > 1.5 * len(ref.split()) + 2


def transcribe(model: Path, clips: list[dict], mode: str, threads: int) -> list[dict]:
    """Transcribe the clips. Each result: id, ref, hyp, ms, audio_ctx, seconds."""
    from .transcribe import read_wav

    lines, meta = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, ex in enumerate(clips):
            pcm = read_wav(Path(ex["path"]))
            raw = Path(tmp) / f"{i}.f32"
            pcm.astype("float32").tofile(raw)
            n = len(pcm)
            ctx = 0 if mode == "full" else sw.audio_ctx(n)
            limit = token_limit(n) if mode == "short-limit" else 0
            lines.append(f"{raw}\t{ctx}\t{limit}")
            meta.append({"id": ex["id"], "ref": ex["text"], "audio_ctx": ctx or 1500,
                         "seconds": round(n / 16000, 2)})
        out = subprocess.run([str(tool()), str(model), str(threads)], input="\n".join(lines) + "\n",
                             capture_output=True, text=True, check=True).stdout.splitlines()
    for m, line in zip(meta, out):
        parts = line.split("\t")
        m["hyp"] = parts[2].strip() if parts[0] == "OK" and len(parts) > 2 else ""
        m["ms"] = int(parts[1]) if parts[0] == "OK" else None
    return meta


def measure(model: Path, data: dict, modes: list[str], threads: int) -> dict:
    result = {}
    for split, clips in data.items():
        result[split] = {}
        for mode in modes:
            t0 = time.time()
            items = transcribe(model, clips, mode, threads)
            s = score([(x["ref"], x["hyp"]) for x in items])
            s["repeats"] = sum(has_repeat(x["ref"], x["hyp"]) for x in items)
            s["mean_ms"] = round(sum(x["ms"] or 0 for x in items) / max(1, len(items)))
            s["items"] = items
            result[split][mode] = s
            print(f"{split:5s} {mode:12s} n={s['n']:3d}  CER {s['cer']:.3f}  WER {s['wer']:.3f}  "
                  f"repeats {s['repeats']}  mean {s['mean_ms']} ms  ({time.time() - t0:.0f} s)", flush=True)
    return result


def model_json(run: Path, info: dict, final_window: str) -> dict:
    """The metadata file next to the ggml model. The app reads it (see docs/android/short-window.md)."""
    ev = info.get("eval_ggml", {}).get("test", {})
    meta = {
        "run": f"{info['speaker']}/{run.name}", "base": info.get("base"),
        "final_window": final_window,
        "short_window": sw.rule() if "short_window" in info.get("params", {}) else None,
        "test": {m: {k: ev[m][k] for k in ("cer", "wer", "n")} for m in ev},
    }
    if final_window == "short" and not meta["short_window"]:
        raise SystemExit("this run was not trained with --short-window")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--run", required=True, help="the training run (a folder in data/models/<speaker>/)")
    ap.add_argument("--model", type=Path, help="the ggml file (default: <run>/ggml/ggml-model-q8_0.bin)")
    ap.add_argument("--modes", default=",".join(MODES), help=f"modes, with commas ({', '.join(MODES)})")
    ap.add_argument("--sets", default="test,val", help="test, val, or both")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--final-window", choices=["full", "short"], default="full",
                    help="the window of the final transcript in the app, for model.json (default: full)")
    ap.add_argument("--no-write", action="store_true", help="do not change run.json and model.json")
    a = ap.parse_args()

    run = settings.MODELS / a.speaker / a.run
    info = json.loads((run / "run.json").read_text())
    model = a.model or run / "ggml" / "ggml-model-q8_0.bin"
    data = collect(info["speaker"], info["params"]["with_words"], info["data"].get("sessions"))
    _, val = split_validation(data["train"])
    sets = {"test": data["test"], "val": val}
    sets = {k: v for k, v in sets.items() if k in a.sets.split(",")}
    result = measure(model, sets, a.modes.split(","), a.threads)
    if a.no_write:
        return
    info.setdefault("eval_ggml", {})
    for split, modes in result.items():
        info["eval_ggml"].setdefault(split, {}).update(modes)
    (run / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    meta = model_json(run, info, a.final_window)
    (model.parent / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"wrote {run / 'run.json'} and {model.parent / 'model.json'}")


if __name__ == "__main__":
    main()
