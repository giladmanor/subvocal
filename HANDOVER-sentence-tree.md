# Handover: the sentence tree and the Hebrew texts (30 Nov 2026)

A session that started in `/Users/gilad/git/sov-app` made these changes in this repository.
The owner asked for them. The owner will continue the work with an agent in this repository.
Nothing is committed. Nothing is installed on a device.

## Git state: read this first

- The folder `android/` is untracked in git. It was untracked before these changes. Thus
  `git diff` does not show the changes. Read the files.
- `git log` shows commits such as `0aa0cb5`, but they do not hold `android/`. Find out why
  before you commit. A different branch or worktree can be the cause.
- These files also have changes that this session did not make: `.gitignore`, `README.md`,
  `subvocal/train.py`, `docs/`, `subvocal/eval_ggml.py`, `subvocal/export_ggml.py` and
  `subvocal/short_window.py`. Do not commit them together with this work without a check.

## Change 1: the preset sentences screen shows a tree of words

The owner's request:

- Move the "add sentence" form to the bottom of the screen. The add button shows only "+".
- Use the rest of the screen to select a sentence. Show the sentences as a tree of words.
  Sentences that have the same word at position k, after the same words, share one node.
- If the words below a node have no branch, show the full sentence at once.
- A touch on the full sentence reads it aloud. A button at the bottom goes back one level.

Example: the sentences are "can i have water please", "can you help me to the toilet" and
"turn on the volume".

- The first level shows "can" and "turn".
- Touch "can": the top shows "can …", and the list shows "i" and "you".
- Touch "i": the screen shows "can i have water please".
- Touch "turn": the screen shows "turn on the volume" at once.

Other behaviour:

- A long press on the full sentence opens the existing delete dialog.
- The red back button "לא" shows on all levels except the first level.
- After an add or a delete, the app builds the tree again. If the current path is not in the
  new tree, the screen goes back to the first level.
- Equal sentences give one leaf. Latin words match without case. Extra spaces are ignored.
- If one sentence is the start of a longer sentence ("turn on" and "turn on the volume"), the
  shorter sentence shows as its own item, "turn on ✓", on a blue background. The next word
  shows after it. Both sentences stay reachable.
- The path stays after the screen turns. The layout direction is still RTL (`ContentOrRtl`).

Files:

- New: `android/app/src/main/java/ai/subvocal/app/SentenceTree.kt`. This is the word tree in
  plain Kotlin, with no Android code. `view(path)` gives a `Choices` list, a `Sentence`, or
  null when the path is not in the tree. The key `END` marks a sentence that stops at a node.
- New: `android/app/src/test/java/ai/subvocal/app/SentenceTreeTest.kt`. It has 8 tests.
- Changed: `PresetsScreen` in `android/app/src/main/java/ai/subvocal/app/MainActivity.kt`.
- Not changed: `PresetStore.kt` and `PttViewModel.kt`.

## Change 2: all the texts that the user sees are in Hebrew

Almost all texts were already in Hebrew. Two labels in `MainActivity.kt` changed:

| Where | Before | Now |
|---|---|---|
| The back button of the sentence tree | `no` | `לא` |
| The large round talk button | `PTT` | `דברו` |

These texts stay in English on purpose:

- The app name "Subvocal" in `res/values/strings.xml`. It is the brand name. Ask the owner if
  a Hebrew name is necessary.
- The technical values `T1`, `T2` and `T2p` on the timing line.
- The names `he-IL`, `Google` and `android/deploy.sh` inside Hebrew messages.
- "+" and "✓".

## Checks done

- `./gradlew testDebugUnitTest` passed: 25 tests, 0 failures.
- `./gradlew assembleDebug` passed.

## Open items

1. Install the app on the device and test the screen with the owner.
2. Find out why `android/` is untracked, then commit the work.
3. Ask the owner if the app name must be in Hebrew.
