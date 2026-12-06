"""Pull the recordings of the training screen ("אימון") from the phone, and make sessions.

The Android app writes the takes to /sdcard/Android/data/ai.subvocal.app/files/recordings/:
index.tsv and <id>_<take>.wav (16 kHz, mono, 16-bit). See TrainingStore.kt.

The script does these steps:

1. It copies the folder from the phone with `adb pull`. It does not delete anything on the phone.
2. It finds the takes that it did not import before. Each session that it makes has a file
   phone.json with the takes in it. A take is the same take if it has the same file name and
   the same time. Thus a second run imports only the new takes.
3. It writes the new takes as normal sessions in data/user-recordings/, in the layout of the Mac
   recorder (see subvocal/groups.py): group.json, sentence-list.tsv, phone.json, and the parts
   sentences/ and words/. Each part has session.json, prompts.tsv, <id>.wav, events.json, and
   full-session.flac (all the takes one after the other, with 0.25 s of silence between them).
4. A part can have only one file for each card ID. If the new takes have two takes of one card,
   the script makes one session for each round: the first session has the first new take of
   each card, the second session has the second new take, and so on.

The sessions have no hyp.tsv. Transcribe them on the review screen of the Mac recorder if
necessary. Then select the sessions on the training screen, or use train.py --sessions.

Usage:
    python -m subvocal.phone_pull --speaker <name>                 # pull and import
    python -m subvocal.phone_pull --speaker <name> --dry-run       # show what it would import
    python -m subvocal.phone_pull --speaker <name> --from <folder>  # import a local copy of the folder
    python -m subvocal.phone_pull --speaker <name> --target <dir>  # write to a different folder
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from .corpus import PROBE_TSV, SENTENCES_TSV, read_tsv, write_tsv
from .groups import LIST_FILE, safe_name
from .review import RECORDINGS

PACKAGE = "ai.subvocal.app"
REMOTE = f"/sdcard/Android/data/{PACKAGE}/files/recordings"
RATE = 16000
GAP = 0.25  # seconds of silence between two takes in full-session.flac (the TAIL of review.py)
PARTS = {"sentence": "sentences", "word": "words"}
SENTENCE_FIELDS = ["id", "section", "text", "niqqud", "phonemes", "gain"]
PHONE_FILE = "phone.json"
# The carrier phrase of a word card. It is the same as CARRIER_NIQQUD in record.py. This module
# does not import record.py, because record.py loads the audio and the transcription modules.
CARRIER_NIQQUD = unicodedata.normalize("NFC", "הַמִּילָּה הִיא")


def adb_path() -> str:
    sdk = os.environ.get("ANDROID_HOME") or str(Path.home() / "Library" / "Android" / "sdk")
    local = Path(sdk) / "platform-tools" / "adb"
    if local.exists():
        return str(local)
    found = shutil.which("adb")
    if not found:
        raise SystemExit("adb is not available. Install the Android platform-tools.")
    return found


def pull(dest: Path, serial: str | None = None) -> Path | None:
    """Copy the recordings folder from the phone into dest. Return the copy, or None if the phone has no folder."""
    adb = [adb_path()] + (["-s", serial] if serial else [])
    check = subprocess.run(adb + ["shell", "ls", REMOTE], capture_output=True, text=True)
    if check.returncode != 0:
        if "No such file" in check.stdout + check.stderr:
            return None
        raise SystemExit(f"adb failed: {(check.stderr or check.stdout).strip()}")
    subprocess.run(adb + ["pull", REMOTE, str(dest)], check=True, stdout=subprocess.DEVNULL)
    return dest / "recordings"


def read_index(folder: Path) -> list[dict]:
    """The takes of the phone folder, in the order of the index (the recording order)."""
    index = folder / "index.tsv"
    if not index.exists():
        return []
    rows = []
    for r in read_tsv(index):
        if (folder / r["file"]).exists():
            r["key"] = f"{r['file']}|{r['time']}"
            rows.append(r)
        else:
            print(f"warning: {r['file']} is in index.tsv, but the file is missing")
    return rows


def imported_keys(target: Path) -> set[str]:
    keys: set[str] = set()
    if target.exists():
        for f in target.glob(f"*/{PHONE_FILE}"):
            keys |= {t["key"] for t in json.loads(f.read_text(encoding="utf-8"))["takes"]}
    return keys


def rounds(takes: list[dict]) -> list[list[dict]]:
    """Split the takes into rounds. Round k has the k-th take of each card ID."""
    seen: dict[str, int] = defaultdict(int)
    out: list[list[dict]] = []
    for t in takes:
        k = seen[t["id"]]
        seen[t["id"]] += 1
        if k == len(out):
            out.append([])
        out[k].append(t)
    return out


def prompt_rows(takes: list[dict], kind: str) -> tuple[list[dict], list[str]]:
    """The rows of prompts.tsv for the takes, from the Mac corpus files (the same IDs)."""
    if kind == "word":
        corpus = {r["id"]: r for r in read_tsv(PROBE_TSV)}
        fields = list(next(iter(corpus.values())).keys())
        fallback = lambda t: {"id": t["id"], "word": t["plain"], "niqqud": t["text"]}  # noqa: E731
    else:
        corpus = {r["id"]: {**r, "gain": ""} for r in read_tsv(SENTENCES_TSV)}
        fields = SENTENCE_FIELDS
        fallback = lambda t: {"id": t["id"], "text": t["plain"], "niqqud": t["text"]}  # noqa: E731
    rows = []
    for t in takes:
        if t["id"] not in corpus:
            print(f"warning: {t['id']} is not in the Mac corpus")
        rows.append({f: (corpus.get(t["id"]) or fallback(t)).get(f, "") for f in fields})
    return rows, fields


def write_part(folder: Path, takes: list[dict], kind: str, speaker: str, group: str, source: Path) -> None:
    import numpy as np
    import soundfile as sf

    part = PARTS[kind]
    out = folder / part
    out.mkdir()
    rows, fields = prompt_rows(takes, kind)
    write_tsv(out / "prompts.tsv", rows, fields)
    items = [{"id": t["id"], "carrier": CARRIER_NIQQUD if kind == "word" else "", "text": t["text"],
              "plain": t["plain"], **({"accept": r.get("accept", "")} if kind == "word" else {})}
             for t, r in zip(takes, rows)]
    events, chunks, frame = [], [], 0
    gap = np.zeros(int(GAP * RATE), dtype=np.float32)
    for i, t in enumerate(takes):
        audio, rate = sf.read(source / t["file"], dtype="float32")
        if rate != RATE or audio.ndim != 1:
            raise SystemExit(f"{t['file']}: expected 16 kHz mono, got {rate} Hz, shape {audio.shape}")
        shutil.copyfile(source / t["file"], out / f"{t['id']}.wav")
        when = datetime.fromisoformat(t["time"]).timestamp()
        # The cut of review.compute_takes ends at the next event, plus TAIL. The "pause" event
        # and the silence after it keep the cut inside this take.
        events.append({"type": "show", "t": frame, "time": when, "index": i, "id": t["id"]})
        frame += len(audio)
        events.append({"type": "pause", "t": frame, "time": when})
        frame += len(gap)
        chunks += [audio, gap]
    events.append({"type": "end", "t": frame, "time": events[-1]["time"]})
    sf.write(out / "full-session.flac", np.concatenate(chunks), RATE)
    (out / "events.json").write_text(json.dumps({"events": events}, ensure_ascii=False))
    meta = {"speaker": speaker, "group": group, "part": part, "list": "android/app/src/main/assets/training-cards.tsv",
            "started": takes[0]["time"][:19], "rate": RATE, "out_rate": RATE, "source": "phone",
            "items": items}
    (out / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    if kind == "sentence":
        write_tsv(folder / LIST_FILE, rows, fields)


def free_name(target: Path, speaker: str, when: datetime) -> str:
    while True:
        name = f"{speaker}-{when.strftime('%Y-%m-%d-%H%M%S')}"
        if not (target / name).exists():
            return name
        when += timedelta(seconds=1)


def write_session(target: Path, speaker: str, takes: list[dict], source: Path, serial: str | None) -> str:
    """Write one session folder with the takes. Write to a temporary folder first, then rename it."""
    now = datetime.now().replace(microsecond=0)
    name = free_name(target, speaker, now)
    tmp = target / f".{name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "group.json").write_text(json.dumps(
        {"speaker": speaker, "created": now.isoformat(), "source": "phone"}, ensure_ascii=False, indent=1))
    for kind in PARTS:
        part_takes = [t for t in takes if t["kind"] == kind]
        if part_takes:
            write_part(tmp, part_takes, kind, speaker, name, source)
    keep = ["key", "file", "id", "kind", "take", "seconds", "time", "end"]
    (tmp / PHONE_FILE).write_text(json.dumps(
        {"serial": serial or "", "pulled": now.isoformat(), "takes": [{k: t[k] for k in keep} for t in takes]},
        ensure_ascii=False, indent=1))
    tmp.rename(target / name)
    return name


def import_folder(source: Path, speaker: str, target: Path = RECORDINGS, dry_run: bool = False,
                  serial: str | None = None) -> dict:
    """Import the new takes of a copy of the phone folder. Return the counts and the session names."""
    speaker = safe_name(speaker)
    if not speaker:
        raise SystemExit("the speaker name is empty")
    takes = read_index(source)
    done = imported_keys(target)
    new = [t for t in takes if t["key"] not in done]
    result = {"on_phone": len(takes), "before": len(takes) - len(new), "new": len(new),
              "sentences": sum(t["kind"] == "sentence" for t in new), "words": sum(t["kind"] == "word" for t in new),
              "sessions": []}
    if dry_run or not new:
        result["sessions"] = [f"(round {k + 1}: {len(r)} takes)" for k, r in enumerate(rounds(new))]
        return result
    target.mkdir(parents=True, exist_ok=True)
    for r in rounds(new):
        result["sessions"].append(write_session(target, speaker, r, source, serial))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True, help="the speaker name for the new sessions")
    ap.add_argument("--from", dest="source", type=Path, help="a local copy of the phone folder (no adb)")
    ap.add_argument("--target", type=Path, default=RECORDINGS, help="the sessions folder (default: data/user-recordings)")
    ap.add_argument("--serial", help="the adb serial of the phone, if more than one phone is connected")
    ap.add_argument("--dry-run", action="store_true", help="show the counts, and do not write sessions")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="subvocal-pull-") as tmp:
        source = a.source or pull(Path(tmp), a.serial)
        if source is None:
            print(f"The phone has no recordings folder ({REMOTE}). Pulled 0 takes.")
            return
        r = import_folder(source, a.speaker, a.target, a.dry_run, a.serial)
    verb = "Would import" if a.dry_run else "Imported"
    print(f"The phone has {r['on_phone']} takes. {r['before']} were imported before.")
    print(f"{verb} {r['new']} new takes ({r['sentences']} sentences, {r['words']} words).")
    for s in r["sessions"]:
        print(f"  {a.target / s}" if not s.startswith("(") else f"  {s}")


if __name__ == "__main__":
    main()
