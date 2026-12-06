"""Export a transcription model to the ggml format of whisper.cpp (for the Android app).

The steps:

1. Load the base model ivrit-ai/whisper-large-v3-turbo. If you give a training run, load its
   LoRA adapter and merge the adapter into the base weights.
2. Convert the merged model to ggml (fp16) with models/convert-h5-to-ggml.py of whisper.cpp.
3. Quantize the ggml model to q8_0 with the whisper-quantize tool of whisper.cpp.

Usage:

    python -m subvocal.export_ggml --speaker gilad --run 2026-11-23-132503
    python -m subvocal.export_ggml --base            # the base model, with no adapter

The result is data/models/<speaker>/<run>/ggml/ggml-model-q8_0.bin (or data/models/base-ggml/
for --base). The data/ folder is not in git. Do not add the model file to git.

This script needs the "train" extras (torch, transformers, peft) and the whisper.cpp source in
android/third_party/whisper.cpp (android/tools/fetch_whisper_cpp.sh gets it).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import settings
from .phonetics import REPO_ROOT

WHISPER_CPP = REPO_ROOT / "android" / "third_party" / "whisper.cpp"
CACHE = Path.home() / ".cache" / "subvocal"
# convert-h5-to-ggml.py reads the mel filters from a copy of the openai/whisper repository.
# We download only this file, from a fixed release tag.
MEL_URL = "https://raw.githubusercontent.com/openai/whisper/v20250625/whisper/assets/mel_filters.npz"
MEL_DIR = CACHE / "openai-whisper"
HOST_BUILD = CACHE / "whisper.cpp-host-build"
# The tokenizer files that the converter reads from the model folder.
TOKEN_FILES = ("vocab.json", "added_tokens.json", "merges.txt", "normalizer.json",
               "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "preprocessor_config.json", "generation_config.json")


def log(msg: str) -> None:
    print(f"[export_ggml] {msg}", flush=True)


def mel_filters() -> Path:
    """Return the folder that contains whisper/assets/mel_filters.npz. Download the file one time."""
    target = MEL_DIR / "whisper" / "assets" / "mel_filters.npz"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        log(f"download {MEL_URL}")
        urllib.request.urlretrieve(MEL_URL, target)
    return MEL_DIR


def merge(base_hf: str, adapter: Path | None, out: Path) -> None:
    """Write the merged model (Transformers format, fp16) and the tokenizer files to out."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(base_hf, torch_dtype=torch.float32)
    if adapter is not None:
        from peft import PeftModel

        log(f"merge the adapter {adapter}")
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.float16).save_pretrained(out)
    # Copy the tokenizer files from the base snapshot. A new version of Transformers can save
    # only tokenizer.json, but the converter needs vocab.json and added_tokens.json.
    snap = Path(snapshot_download(base_hf, allow_patterns=list(TOKEN_FILES)))
    for name in TOKEN_FILES:
        if (snap / name).exists():
            shutil.copy(snap / name, out / name)


def cmake_bin() -> str:
    """Find cmake: first on the PATH, then in the Android SDK."""
    found = shutil.which("cmake")
    if found:
        return found
    sdk = Path.home() / "Library" / "Android" / "sdk" / "cmake"
    for cand in sorted(sdk.glob("*/bin/cmake"), reverse=True):
        return str(cand)
    sys.exit("cmake is not available. Install it with: brew install cmake")


def cmake_build(src: Path, build: Path, target: str, extra: list[str] | None = None) -> None:
    """Configure (one time) and build a CMake target for this computer."""
    cmake = cmake_bin()
    log(f"build {target} with {cmake}")
    if not (build / "CMakeCache.txt").exists():
        gen = []
        ninja = Path(cmake).parent / "ninja"
        if ninja.exists() or shutil.which("ninja"):
            gen = ["-G", "Ninja"] + ([f"-DCMAKE_MAKE_PROGRAM={ninja}"] if ninja.exists() else [])
        flags = []
        if sys.platform == "darwin":
            # The CMake of the Android SDK does not find the C++ headers of the macOS SDK.
            sdk_root = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True).stdout.strip()
            if sdk_root:
                flags = [f"-DCMAKE_CXX_FLAGS=-isystem {sdk_root}/usr/include/c++/v1"]
        subprocess.run([cmake, "-S", str(src), "-B", str(build), *gen, *flags,
                        "-DCMAKE_BUILD_TYPE=Release", "-DWHISPER_BUILD_TESTS=OFF",
                        "-DWHISPER_SDL2=OFF", "-DBUILD_SHARED_LIBS=OFF", *(extra or [])], check=True)
    subprocess.run([cmake, "--build", str(build), "--target", target, "--config", "Release", "-j"], check=True)


def quantize_tool() -> Path:
    """Build whisper-quantize for this computer (one time) and return its path."""
    tool = HOST_BUILD / "bin" / "whisper-quantize"
    if not tool.exists():
        cmake_build(WHISPER_CPP, HOST_BUILD, "whisper-quantize")
    return tool


def export(adapter: Path | None, out_dir: Path, base_hf: str, qtype: str = "q8_0",
           keep: bool = False) -> Path:
    if not (WHISPER_CPP / "models" / "convert-h5-to-ggml.py").exists():
        sys.exit(f"whisper.cpp is not in {WHISPER_CPP}. Run android/tools/fetch_whisper_cpp.sh.")
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = out_dir / "hf-merged"
    f16 = out_dir / "ggml-model.bin"
    final = out_dir / f"ggml-model-{qtype}.bin"

    if f16.exists() and not (hf_dir / "config.json").exists():
        log(f"use the fp16 ggml file of an earlier export: {f16}")
    else:
        log("step 1: merge")
        merge(base_hf, adapter, hf_dir)
        log("step 2: convert to ggml fp16")
        subprocess.run([sys.executable, str(WHISPER_CPP / "models" / "convert-h5-to-ggml.py"),
                        str(hf_dir), str(mel_filters()), str(out_dir)], check=True)
    log(f"step 3: quantize to {qtype}")
    subprocess.run([str(quantize_tool()), str(f16), str(final), qtype], check=True)
    if not keep:
        shutil.rmtree(hf_dir, ignore_errors=True)
        f16.unlink(missing_ok=True)
    log(f"done: {final} ({final.stat().st_size / 1e6:.0f} MB)")
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", help="the speaker of the training run")
    ap.add_argument("--run", help="the training run (a folder in data/models/<speaker>/)")
    ap.add_argument("--base", action="store_true", help="export the base model, with no adapter")
    ap.add_argument("--qtype", default="q8_0", help="the quantization type (default: q8_0)")
    ap.add_argument("--keep", action="store_true", help="keep the merged model and the fp16 ggml file")
    args = ap.parse_args()

    base_hf = settings.BASES["turbo"]["hf"]
    if args.base:
        export(None, settings.MODELS / "base-ggml", base_hf, args.qtype, args.keep)
        return
    if not (args.speaker and args.run):
        ap.error("give --speaker and --run, or --base")
    run = settings.MODELS / args.speaker / args.run
    adapter = run / "adapter"
    if not (adapter / "adapter_config.json").exists():
        sys.exit(f"no adapter in {adapter}")
    import json

    info = json.loads((run / "run.json").read_text())
    base_hf = next((b["hf"] for b in settings.BASES.values() if b["label"] == info.get("base")), base_hf)
    export(adapter, run / "ggml", base_hf, args.qtype, args.keep)


if __name__ == "__main__":
    main()
