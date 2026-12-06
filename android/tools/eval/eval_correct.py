"""Evaluate the correction of the Android app (version 2) on real pairs of recordings.

A pair is two recordings of the same sentence by the same person. The script looks for pairs in
data/user-recordings (read only):

- "wav": two WAV clips of the same sentence ID in two folders (other sessions, the test folder,
  or an `_old` folder with a take that the recording app did not keep).
- "flac": a retake in a session. The events of the session show the same sentence two times.
  The earlier take is the part of full-session.flac between its "show" event and the next event.

For each ordered pair (R1, R2), the tool android/tools/eval/eval_correct.cpp runs the steps of the
app: T1 from R1, T2 from R2, T2p from R2 with T1 as the prompt, and the forced score of each
candidate against R1 and R2. This script selects a candidate with the rule of Correction.kt, and
prints the CER and the WER of T1 alone and of the combination.

Usage (from the root of the repository):
    .venv/bin/python android/tools/eval/eval_correct.py [--speakers gilad gilad-whisper] [--threads 8]
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from subvocal import short_window as sw  # noqa: E402
from subvocal.export_ggml import CACHE, cmake_build  # noqa: E402
from subvocal.train import score  # noqa: E402

RECORDINGS = ROOT / "data" / "user-recordings"
MODEL = ROOT / "data" / "models" / "gilad" / "2026-11-28-165720" / "ggml" / "ggml-model-q8_0.bin"
# The sessions of the training data of the model above. A test folder is not training data.
TRAIN_SESSIONS = {"gilad-2026-11-23-092316", "gilad-2026-11-23-073603", "gilad-2026-11-23-070932"}
EVAL_SRC = ROOT / "android" / "tools" / "eval"
EVAL_BUILD = CACHE / "eval-build"
SILENCE_PEAK = 0.01  # the same as the app (-40 dBFS)


def tool() -> Path:
    exe = EVAL_BUILD / "eval_correct"
    srcs = [EVAL_SRC / "eval_correct.cpp", ROOT / "android/app/src/main/cpp/correct.cpp"]
    if not exe.exists() or any(exe.stat().st_mtime < s.stat().st_mtime for s in srcs):
        cmake_build(EVAL_SRC, EVAL_BUILD, "eval_correct")
    return exe


def token_limit(n: int) -> int:
    return n // 1600 + 16  # the same as finalMaxTokens() in WhisperModel.kt


def references() -> dict[str, str]:
    refs = {}
    for f in RECORDINGS.rglob("*.tsv"):
        lines = f.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith("id\t"):
            continue
        head = lines[0].split("\t")
        if "text" not in head or "section" not in head:
            continue
        i = head.index("text")
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) > i and parts[0].startswith("S"):
                refs.setdefault(parts[0], parts[i])
    return refs


def session_of(path: Path) -> tuple[str, str]:
    rel = path.relative_to(RECORDINGS).parts
    session = rel[0]
    speaker = json.loads((RECORDINGS / session / "group.json").read_text())["speaker"]
    return session, speaker


def is_train(path: Path) -> bool:
    session, _ = session_of(path)
    return session in TRAIN_SESSIONS and "test" not in path.parts and "_old" not in path.parts


def collect(speakers: set[str]) -> dict[str, list[dict]]:
    """All takes of each sentence ID, as {id: [{name, pcm, train}]}."""
    import numpy as np
    import soundfile as sf

    takes = defaultdict(list)
    for wav in sorted(RECORDINGS.rglob("S*.wav")):
        session, speaker = session_of(wav)
        if speaker not in speakers:
            continue
        pcm, rate = sf.read(wav, dtype="float32", always_2d=True)
        if rate != 16000:
            continue
        takes[wav.stem].append({"name": str(wav.relative_to(RECORDINGS)), "pcm": pcm.mean(axis=1),
                                "train": is_train(wav), "kind": "wav"})
    for ev_file in sorted(RECORDINGS.rglob("events.json")):
        session, speaker = session_of(ev_file)
        flac = ev_file.parent / "full-session.flac"
        if speaker not in speakers or not flac.exists():
            continue
        events = json.loads(ev_file.read_text())["events"]
        seen = set()
        for i, e in enumerate(events):
            if e["type"] != "show" or i + 1 >= len(events):
                continue
            sid = e.get("id")
            later = [x for x in events[i + 1:] if x["type"] == "show" and x.get("id") == sid]
            if sid in seen or not later or not sid.startswith("S"):
                seen.add(sid)
                continue
            seen.add(sid)
            # The earlier take: from this "show" event to the next event (48 kHz positions).
            audio, rate = sf.read(flac, dtype="float32", always_2d=True,
                                  start=e["t"], stop=events[i + 1]["t"])
            pcm = audio.mean(axis=1)
            if rate != 16000:
                import soxr  # the same resampler as subvocal/record.py
                pcm = soxr.resample(pcm, rate, 16000).astype(np.float32)
            takes[sid].append({"name": f"{ev_file.parent.relative_to(RECORDINGS)}/flac:{sid}#1",
                               "pcm": pcm, "train": False, "kind": "flac"})
    return takes


def select(cands: list[tuple[str, str]], scores: dict[str, list[tuple[float, int]]]) -> tuple[str, str]:
    """The rule of Correction.kt: the best mean log probability for each token over both
    recordings. The order T2p, T2, T1 decides a tie. Blank and repeated texts are skipped."""
    best = None
    seen = set()
    for src, text in cands:
        key = " ".join(text.split())
        if not key or key in seen:
            continue
        seen.add(key)
        s = [x for x in scores[src] if x[1] > 0]
        if not s:
            continue
        value = sum(x[0] for x in s) / sum(x[1] for x in s)
        if best is None or value > best[0]:
            best = (value, src, text)
    return (best[1], best[2]) if best else ("T2", cands[1][1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", nargs="+", default=["gilad", "gilad-whisper"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out", type=Path, help="write the items as JSON to this file")
    args = ap.parse_args()

    refs = references()
    takes = collect(set(args.speakers))
    pairs = []
    for sid, ts in takes.items():
        ts = [t for t in ts if abs(t["pcm"]).max() >= SILENCE_PEAK and len(t["pcm"]) >= 4800]
        if sid not in refs or len(ts) < 2:
            continue
        for a, b in itertools.permutations(ts, 2):
            pairs.append((sid, a, b))
    print(f"{len(pairs)} ordered pairs, {len({p[0] for p in pairs})} sentences", flush=True)

    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for sid, a, b in pairs:
            for t in (a, b):
                if t["name"] not in files:
                    f = Path(tmp) / f"{len(files)}.f32"
                    t["pcm"].astype("float32").tofile(f)
                    files[t["name"]] = f
            na, nb = len(a["pcm"]), len(b["pcm"])
            lines.append(f"{files[a['name']]}\t{sw.audio_ctx(na)}\t{token_limit(na)}\t"
                         f"{files[b['name']]}\t{sw.audio_ctx(nb)}\t{token_limit(nb)}")
        out = subprocess.run([str(tool()), str(args.model), str(args.threads)], input="\n".join(lines) + "\n",
                             capture_output=True, text=True, check=True)
    sys.stderr.write("".join(sorted(set(out.stderr.splitlines(keepends=True)))))

    items = []
    for (sid, a, b), line in zip(pairs, out.stdout.splitlines()):
        p = line.split("\t")
        if p[0] != "OK":
            print("error", sid, line)
            continue
        ms_t1, ms_t2, ms_t2p = map(int, p[1:4])
        t1, t2, t2p = p[4], p[5], p[6]
        nums = p[7:]
        scores, ms_score = {}, 0
        for k, src in enumerate(("T1", "T2", "T2p")):
            v = nums[6 * k:6 * k + 6]
            scores[src] = [(float(v[0]), int(v[1])), (float(v[3]), int(v[4]))]
            ms_score += int(v[2]) + int(v[5])
        src, sel = select([("T2p", t2p), ("T2", t2), ("T1", t1)], scores)
        items.append({"id": sid, "r1": a["name"], "r2": b["name"], "ref": refs[sid],
                      "unseen": not a["train"] and not b["train"], "flac": "flac" in (a["kind"], b["kind"]),
                      "t1": t1, "t2": t2, "t2p": t2p, "selected": sel, "source": src, "scores": scores,
                      "ms": {"t1": ms_t1, "t2": ms_t2, "t2p": ms_t2p, "score": ms_score}})

    def report(label: str, xs: list[dict]) -> None:
        if not xs:
            return
        print(f"\n{label}: {len(xs)} ordered pairs, {len({x['id'] for x in xs})} sentences")
        for name, key in (("T1 alone", "t1"), ("T2 alone", "t2"), ("T2p alone", "t2p"),
                          ("combination", "selected")):
            s = score([(x["ref"], x[key]) for x in xs])
            print(f"  {name:12s} CER {s['cer']:.3f}  WER {s['wer']:.3f}")
        oracle = []
        for x in xs:
            best = min((x["t1"], x["t2"], x["t2p"]), key=lambda h: score([(x["ref"], h)])["cer"])
            oracle.append((x["ref"], best))
        s = score(oracle)
        print(f"  {'oracle':12s} CER {s['cer']:.3f}  WER {s['wer']:.3f}  (the best of the three)")
        src = defaultdict(int)
        for x in xs:
            src[x["source"]] += 1
        print("  selected:", dict(src))

    report("All pairs", items)
    report("Pairs with no training clip", [x for x in items if x["unseen"]])
    report("WAV pairs only", [x for x in items if not x["flac"]])
    n = max(1, len(items))
    mean = {k: round(sum(x["ms"][k] for x in items) / n) for k in ("t1", "t2", "t2p", "score")}
    print(f"\nMean laptop time (ms, CPU, {args.threads} threads): {mean}")
    print("\nPairs where the combination is not T1:")
    for x in items:
        if " ".join(x["selected"].split()) != " ".join(x["t1"].split()):
            print(f"  {x['id']}  ref: {x['ref']}\n     T1: {x['t1']}\n     T2: {x['t2']}\n    T2p: {x['t2p']}\n"
                  f"    -> {x['source']}: {x['selected']}")
    if args.out:
        args.out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
