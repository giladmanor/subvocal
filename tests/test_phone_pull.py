"""Tests of subvocal/phone_pull.py. Run: .venv/bin/python -m unittest tests.test_phone_pull"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from subvocal import phone_pull, review, train
from subvocal.corpus import read_tsv
from subvocal.record import CARRIER_NIQQUD

HEADER = "file\tid\tkind\ttake\tseconds\ttime\tend\ttext\tplain\n"


def phone_folder(root: Path, takes: list[tuple[str, str, int, str]]) -> Path:
    """A copy of the phone folder. Each take: (id, kind, take, time)."""
    folder = root / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for i, (cid, kind, take, time) in enumerate(takes):
        name = f"{cid}_{take}.wav"
        audio = 0.3 * np.sin(np.arange(16000 + 800 * i) / 16000 * 2 * np.pi * 220).astype(np.float32)
        sf.write(folder / name, audio, 16000, subtype="PCM_16")
        text, plain = ("שִׁיר", "שיר") if kind == "word" else ("טֶקְסְט.", "טקסט.")
        lines.append(f"{name}\t{cid}\t{kind}\t{take}\t{len(audio) / 16000}\t{time}\tsilence\t{text}\t{plain}\n")
    (folder / "index.tsv").write_text("".join(lines), encoding="utf-8")
    return folder


class PhonePullTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.target = self.root / "user-recordings"

    def tearDown(self):
        self.tmp.cleanup()

    def test_import_makes_a_session_in_the_mac_layout(self):
        src = phone_folder(self.root / "phone", [
            ("S121", "sentence", 1, "2026-12-06T10:00:00+02:00"),
            ("P01", "word", 1, "2026-12-06T10:00:10+02:00"),
            ("S257", "sentence", 1, "2026-12-06T10:00:20+02:00"),
        ])
        r = phone_pull.import_folder(src, "Abba Test", self.target)
        self.assertEqual((r["on_phone"], r["new"], r["sentences"], r["words"]), (3, 3, 2, 1))
        self.assertEqual(len(r["sessions"]), 1)
        group = self.target / r["sessions"][0]
        self.assertTrue(group.name.startswith("abba-test-"))
        self.assertEqual(json.loads((group / "group.json").read_text())["speaker"], "abba-test")
        self.assertEqual([x["id"] for x in read_tsv(group / "sentence-list.tsv")], ["S121", "S257"])

        sent = group / "sentences"
        meta = json.loads((sent / "session.json").read_text())
        self.assertEqual([it["id"] for it in meta["items"]], ["S121", "S257"])
        self.assertEqual(meta["rate"], 16000)
        prompts = read_tsv(sent / "prompts.tsv")
        self.assertEqual(prompts[0]["text"], "ג׳ודי וג׳ורג׳ הגיעו מלונדון.")  # from the Mac corpus
        self.assertTrue((sent / "S121.wav").exists() and (sent / "full-session.flac").exists())
        words = json.loads((group / "words" / "session.json").read_text())
        self.assertEqual(words["items"][0]["carrier"], CARRIER_NIQQUD)
        self.assertEqual(read_tsv(group / "words" / "prompts.tsv")[0]["word"], "שיר")

        # The review tools cut the same clips from full-session.flac and events.json.
        with mock.patch.object(review, "RECORDINGS", self.target):
            s = review.load_session(f"{group.name}/sentences")
        kept = [t for t in s["takes"] if t["kept"]]
        self.assertEqual([t["id"] for t in kept], ["S121", "S257"])
        full, _ = sf.read(sent / "full-session.flac", dtype="float32")
        for t in kept:
            clip = full[int(t["start"] * 16000):int(t["cut_end"] * 16000)]
            wav, _ = sf.read(sent / f"{t['id']}.wav", dtype="float32")
            self.assertTrue(np.allclose(clip[:len(wav)], wav, atol=1e-4))
            self.assertTrue(np.all(clip[len(wav):] == 0))  # only the silence after the take

    def test_train_collect_reads_the_session(self):
        src = phone_folder(self.root / "phone", [
            ("S121", "sentence", 1, "2026-12-06T10:00:00+02:00"),
            ("P01", "word", 1, "2026-12-06T10:00:10+02:00"),
        ])
        r = phone_pull.import_folder(src, "abba", self.target)
        with mock.patch.object(review, "RECORDINGS", self.target), \
             mock.patch("subvocal.groups.RECORDINGS", self.target), \
             mock.patch.object(train, "RECORDINGS", self.target):
            data = train.collect("abba", with_words=True, sessions=r["sessions"])
        by_id = {x["id"]: x for x in data["train"]}
        self.assertEqual(set(by_id), {"S121", "P01"})
        # The label is the text that the phone showed (the "plain" column of index.tsv).
        self.assertEqual(by_id["S121"]["text"], "טקסט.")
        self.assertEqual(by_id["P01"]["text"], "המילה היא שיר")

    def test_a_second_run_imports_only_the_new_takes(self):
        takes = [("S121", "sentence", 1, "2026-12-06T10:00:00+02:00")]
        src = phone_folder(self.root / "phone", takes)
        first = phone_pull.import_folder(src, "abba", self.target)
        again = phone_pull.import_folder(src, "abba", self.target)
        self.assertEqual((again["new"], again["before"], again["sessions"]), (0, 1, []))

        takes.append(("S121", "sentence", 2, "2026-12-06T11:00:00+02:00"))
        src = phone_folder(self.root / "phone", takes)
        third = phone_pull.import_folder(src, "abba", self.target)
        self.assertEqual((third["new"], third["before"]), (1, 1))
        self.assertNotEqual(first["sessions"], third["sessions"])
        self.assertEqual(len([p for p in self.target.iterdir() if not p.name.startswith(".")]), 2)

    def test_two_new_takes_of_one_card_go_to_two_sessions(self):
        src = phone_folder(self.root / "phone", [
            ("S121", "sentence", 1, "2026-12-06T10:00:00+02:00"),
            ("S257", "sentence", 1, "2026-12-06T10:00:10+02:00"),
            ("S121", "sentence", 2, "2026-12-06T10:00:20+02:00"),
        ])
        r = phone_pull.import_folder(src, "abba", self.target)
        self.assertEqual(len(r["sessions"]), 2)
        ids = [sorted(p.stem for p in (self.target / s / "sentences").glob("*.wav")) for s in r["sessions"]]
        self.assertEqual(ids, [["S121", "S257"], ["S121"]])

    def test_dry_run_writes_nothing(self):
        src = phone_folder(self.root / "phone", [("S121", "sentence", 1, "2026-12-06T10:00:00+02:00")])
        r = phone_pull.import_folder(src, "abba", self.target, dry_run=True)
        self.assertEqual(r["new"], 1)
        self.assertFalse(self.target.exists())

    def test_an_empty_phone_folder_imports_nothing(self):
        (self.root / "empty").mkdir()
        r = phone_pull.import_folder(self.root / "empty", "abba", self.target)
        self.assertEqual((r["on_phone"], r["new"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
