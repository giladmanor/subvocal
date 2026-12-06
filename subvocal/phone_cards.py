"""Make the card list of the training screen ("אימון") of the Android app.

The list has 100 sentences and the 44 words of the word test (prompts/probe.tsv).

- The sentences: the plain coverage selection of subvocal/select.py (all weights 1, no
  speaker profile). This is the same selection as for a speaker with no word test. The
  selection never takes a sentence of the test set (prompts/test-set.tsv).
- The words: all the rows of prompts/probe.tsv, in their order. The app shows each word
  after the carrier phrase "הַמִּילָּה הִיא", as the Mac recorder does.
- The order: the app shows one word after each two or three sentences, so that the
  words are spread evenly in the list.

The IDs are the IDs of the Mac corpus (S001..., P01...). The result is the asset
android/app/src/main/assets/training-cards.tsv with the columns id, kind, text, plain.
"kind" is "sentence" or "word". "text" has niqqud. "plain" has no niqqud.

Usage:
    python -m subvocal.phone_cards            # write the asset
    python -m subvocal.phone_cards --check    # fail if the asset is not up to date
"""

from __future__ import annotations

import argparse
import sys

from .corpus import PROBE_TSV, SENTENCES_TSV, read_tsv
from .phonetics import PHONEMES, REPO_ROOT
from .select import select
from .testset import test_ids

ASSET = REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "training-cards.tsv"
SENTENCE_COUNT = 100
FIELDS = ["id", "kind", "text", "plain"]


def sentence_cards(n: int = SENTENCE_COUNT) -> list[dict]:
    rows = read_tsv(SENTENCES_TSV)
    chosen = select(rows, {p: 1.0 for p in PHONEMES}, n, sorted(test_ids()))
    return [{"id": r["id"], "kind": "sentence", "text": r.get("niqqud") or r["text"], "plain": r["text"]}
            for r in chosen]


def word_cards() -> list[dict]:
    return [{"id": r["id"], "kind": "word", "text": r.get("niqqud") or r["word"], "plain": r["word"]}
            for r in read_tsv(PROBE_TSV)]


def interleave(sentences: list[dict], words: list[dict]) -> list[dict]:
    """Put the words evenly between the sentences. The order in each list stays the same."""
    out: list[dict] = []
    total = len(sentences) + len(words)
    si = wi = 0
    for k in range(total):
        # Take a word when the share of the words so far is below the total share.
        if wi < len(words) and (si >= len(sentences) or (wi + 1) * total <= (k + 1) * len(words)):
            out.append(words[wi])
            wi += 1
        else:
            out.append(sentences[si])
            si += 1
    return out


def cards() -> list[dict]:
    return interleave(sentence_cards(), word_cards())


def to_tsv(rows: list[dict]) -> str:
    for r in rows:
        if any("\t" in r[f] or "\n" in r[f] for f in FIELDS):
            raise ValueError(f"a tab or a line break in card {r['id']}")
    return "\t".join(FIELDS) + "\n" + "".join("\t".join(r[f] for f in FIELDS) + "\n" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if the asset is not up to date")
    args = ap.parse_args()
    rows = cards()
    text = to_tsv(rows)
    if args.check:
        same = ASSET.exists() and ASSET.read_text(encoding="utf-8") == text
        print("The asset is up to date." if same else f"The asset is not up to date: {ASSET}")
        sys.exit(0 if same else 1)
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(text, encoding="utf-8")
    kinds = [r["kind"] for r in rows]
    print(f"Wrote {len(rows)} cards ({kinds.count('sentence')} sentences, {kinds.count('word')} words) to {ASSET}")


if __name__ == "__main__":
    main()
