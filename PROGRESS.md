# Progress log

## 2026-12-12
- Split the 1,809 English MINDS-14 calls into 360 for development and 1,449 for evaluation, stratified by intent and locale, and froze the split in `results/split.csv`.
- Transcribed every call with Whisper tiny, base, small and medium.
- Measured one full turn per model. Running the whole pipeline on every call and every combination would have taken about 31 hours, so I split the run: intent only on all 1,449 evaluation calls, and the full spoken pipeline on 140 of them (10 per intent) for latency and reply checks.
- Revised the system prompt on development calls only. The 7B model went from 90.3% to 95.0% on the dataset's transcripts.

## 2026-12-22
- Found that the transcripts shipped with MINDS-14 are not human. The dataset paper (Gerz et al. 2021, section 4) says they are the top output of Google's speech recogniser, and they contain errors such as "Uncle freeze my card". I had planned to use them as perfect speech recognition and as the reference for word error rate. Neither holds, so that arm is now called Google ASR and the word error figures are called disagreement with Google ASR.
- Froze the prompt and started the evaluation grid with the 7B model.
- Wrote the evaluation, latency runner, reply checks, demo, tests and CI.

## 2026-12-23
- Finished the 7B grid: 7,245 predictions, 1,449 per text source.
- First 7B reading: 92.5% with Whisper tiny, 95.7% with base, 96.8% with small, 97.4% with medium, and 96.1% with the Google text. Whisper medium beats the text I had planned to treat as perfect.
- Ran the demo end to end on a synthetic call.
- Finished the 14B grid. It scores higher on every text source, but only the gain with Whisper small is significant after Holm's correction.
- Timed 1,120 full turns. No configuration has a median under 2 s to first audio; the best is 2.98 s. The LLM's first sentence and the voice take most of it, not Whisper.
- Read the calls where Whisper failed and Google's text did not, the reverse, and the calls that fail everywhere. Notes are in `results/error_notes.md`.
- Noticed that replies about withdrawal limits state amounts I never gave the model, and added a count of them to the reply checks.
- Wrote the README.
