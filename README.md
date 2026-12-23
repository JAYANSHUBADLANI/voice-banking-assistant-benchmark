# Voice banking assistant benchmark

A voice assistant that answers bank calls entirely on a laptop: Whisper turns the call into text, a local Qwen2.5 model names the caller's intent and writes a short reply, and Kokoro speaks it. I built it to measure two things on 1,449 recorded spoken requests from the MINDS-14 dataset: where the wrong answers come from, and where the waiting time goes.

**Headline: the assistant names the right one of 14 intents on 96.8% of calls with Whisper small and the 7B model, but takes a median 3.1 s to start speaking. No configuration reached my 2 s target, and speech recognition is not what holds it back.**

![Intent accuracy against time to first audio](results/accuracy_vs_latency.png)

## What I expected, and what happened

| Claim I started with | Result |
|---|---|
| 1. Most intent errors come from speech recognition, not the LLM | **Not supported, except for Whisper tiny.** From base upward, accuracy on Whisper text is not significantly below accuracy on the dataset's own transcripts. With medium it is higher. The test is weaker than I planned, because those transcripts turned out to be machine-made (see below). |
| 2. A bigger Whisper is worth its extra time within 2 s to first audio | **Failed on the budget.** The fastest setup has a median of 2.98 s. Moving from tiny to small costs little time (+0.16 s with the 7B model) and gains 4.2 points. Medium adds another 0.45 s for a gain that is not significant. |
| 3. A small LLM is enough; a larger one is not significantly better | **Mixed.** The 14B model scores higher on every text source, by 0.7 to 1.4 points, but only the gain with Whisper small is significant after correction. It costs 1.1 s more to first audio there. |

If I had to pick one setup, it would be Whisper small with the 7B model. The 14B model takes accuracy to 98.0%, at 4.3 s to first audio.

## The transcripts are not human

I planned to feed the LLM the MINDS-14 transcripts as "perfect speech recognition" and to score Whisper against them. The dataset paper ([Gerz et al. 2021](https://arxiv.org/abs/2104.08524), section 4) says they are the top output of Google's speech recogniser, and they show it: one reads "Uncle freeze my card".

So this study has no perfect-transcript arm. That text is called **Google ASR** throughout, and the word error formula against it is reported as **disagreement**, not as word error rate. Beating it does not mean Whisper is perfect, and a gap of zero does not mean speech recognition causes no errors.

## Intent accuracy

1,449 evaluation calls per cell, with 95% bootstrap intervals. An answer outside the 14 intents counts as wrong.

| Text source | 7B accuracy | 7B macro F1 | 14B accuracy | 14B macro F1 |
|---|---|---|---|---|
| Whisper tiny | 92.5% (91.1 to 93.9) | 92.7 (91.2 to 94.0) | 93.9% (92.6 to 95.1) | 94.0 (92.7 to 95.2) |
| Whisper base | 95.7% (94.5 to 96.6) | 95.7 (94.6 to 96.7) | 96.3% (95.3 to 97.2) | 96.4 (95.4 to 97.3) |
| Whisper small | 96.8% (95.9 to 97.7) | 96.8 (95.8 to 97.7) | 98.0% (97.2 to 98.7) | 98.0 (97.3 to 98.7) |
| Whisper medium | 97.4% (96.6 to 98.2) | 97.5 (96.6 to 98.2) | 98.1% (97.4 to 98.8) | 98.2 (97.5 to 98.8) |
| Google ASR text | 96.1% (95.0 to 97.0) | 96.1 (95.0 to 97.0) | 96.9% (96.0 to 97.7) | 96.9 (96.0 to 97.7) |

## Where the errors come from

Each row compares the same LLM on the same calls with two different texts. p values are exact McNemar tests, adjusted with Holm's method across all 19 comparisons in the study.

| LLM | Whisper | Accuracy gap, Google minus Whisper (points) | Whisper errors | of which right on Google text | Right on Whisper, wrong on Google | Adjusted p |
|---|---|---|---|---|---|---|
| 7B | tiny | +3.5 (+2.3 to +4.8) | 108 | 76 | 25 | under 0.001 |
| 7B | base | +0.4 (-0.6 to +1.4) | 63 | 33 | 27 | 1.00 |
| 7B | small | -0.7 (-1.7 to +0.2) | 47 | 19 | 29 | 0.77 |
| 7B | medium | -1.4 (-2.2 to -0.6) | 37 | 9 | 29 | 0.022 |
| 14B | tiny | +3.0 (+1.7 to +4.1) | 88 | 67 | 24 | under 0.001 |
| 14B | base | +0.6 (-0.5 to +1.6) | 53 | 33 | 25 | 1.00 |
| 14B | small | -1.1 (-1.9 to -0.4) | 29 | 7 | 23 | 0.057 |
| 14B | medium | -1.2 (-2.0 to -0.5) | 27 | 7 | 25 | 0.025 |

With Whisper medium and the 7B model, 9 of 37 errors go away when the LLM reads Google's text instead. With tiny it is 76 of 108.

A second check avoids trusting either recogniser. Google and Whisper medium wrote identical words for 569 calls, and that text is very likely correct. On those calls the 7B model still gets 9 wrong and the 14B model 8, so those errors belong mostly to the LLM or the labels. These calls are probably easier than average, so the accuracy on them (98.4% and 98.6%) should not be read as a ceiling for all calls.

Reading the errors gives the same picture. Whisper's failures mostly come from losing the one word that matters ("existing loan" became "existing lawn"). The calls that fail on every text source are mostly clear speech with a debatable label. Examples are in [results/error_notes.md](results/error_notes.md).

### Bigger Whisper

| Step up | 7B gain (points) | 7B adjusted p | 14B gain (points) | 14B adjusted p |
|---|---|---|---|---|
| tiny to base | +3.1 | under 0.001 | +2.4 | 0.001 |
| base to small | +1.1 | 0.18 | +1.7 | 0.001 |
| small to medium | +0.7 | 0.35 | +0.1 | 1.00 |

### Bigger LLM

| Text source | 14B minus 7B (points) | Only 14B right | Only 7B right | Adjusted p |
|---|---|---|---|---|
| Whisper tiny | +1.4 (+0.4 to +2.4) | 38 | 18 | 0.10 |
| Whisper base | +0.7 (-0.1 to +1.5) | 23 | 13 | 0.66 |
| Whisper small | +1.2 (+0.6 to +1.9) | 22 | 4 | 0.007 |
| Whisper medium | +0.7 (+0.1 to +1.2) | 14 | 4 | 0.25 |
| Google ASR text | +0.8 (+0.1 to +1.6) | 22 | 10 | 0.35 |

### Disagreement with Google ASR

| Whisper | All | en-US | en-GB | en-AU | Calls with identical words |
|---|---|---|---|---|---|
| tiny | 30.9% | 38.8% | 29.1% | 26.5% | 25.7% |
| base | 26.5% | 35.3% | 26.4% | 19.8% | 33.5% |
| small | 24.7% | 35.3% | 23.8% | 17.4% | 38.1% |
| medium | 23.9% | 36.0% | 21.1% | 17.2% | 39.3% |

Most of the disagreement is words that Whisper wrote and Google did not (3,504 insertions against 243 deletions for medium). In the calls I read, Google was often the one dropping words.

## Where the time goes

140 evaluation calls, 10 per intent, run through the full spoken pipeline for every configuration. Each cell is median / 90th percentile in seconds, on a MacBook Air (Apple M5, 16 GB, macOS 27.2.1) on mains power with nothing else heavy running.

| LLM | Whisper | Speech to text | LLM first sentence ready | LLM done | Voice, first sentence | First audio, streaming | First audio, not streaming |
|---|---|---|---|---|---|---|---|
| 7B | tiny | 0.07 / 0.12 | 1.18 / 1.51 | 2.05 / 2.88 | 1.71 / 2.36 | 2.98 / 3.93 | 4.14 / 5.50 |
| 7B | base | 0.09 / 0.16 | 1.18 / 1.55 | 2.08 / 2.94 | 1.73 / 2.38 | 3.00 / 4.02 | 4.24 / 5.46 |
| 7B | small | 0.19 / 0.33 | 1.20 / 1.59 | 2.12 / 2.77 | 1.71 / 2.37 | 3.14 / 4.11 | 4.32 / 5.41 |
| 7B | medium | 0.44 / 0.80 | 1.22 / 1.61 | 2.19 / 3.06 | 1.85 / 2.38 | 3.59 / 4.46 | 4.73 / 6.04 |
| 14B | tiny | 0.10 / 0.17 | 2.44 / 3.42 | 4.90 / 6.04 | 1.34 / 2.48 | 3.87 / 6.07 | 7.00 / 8.93 |
| 14B | base | 0.16 / 0.24 | 2.42 / 3.55 | 4.96 / 6.06 | 1.34 / 2.57 | 3.91 / 6.31 | 7.28 / 9.05 |
| 14B | small | 0.32 / 0.46 | 2.51 / 3.55 | 5.09 / 6.04 | 1.40 / 2.65 | 4.28 / 6.56 | 7.50 / 9.11 |
| 14B | medium | 0.66 / 1.07 | 2.58 / 3.65 | 5.19 / 6.18 | 1.46 / 2.72 | 4.89 / 6.98 | 8.02 / 10.01 |

- Time to first audio counts from the end of the call recording. Streaming speaks the first sentence as soon as it is complete, while the LLM is still writing.
- With Whisper small and the 7B model, speech to text is 0.19 s of the 3.14 s. Waiting for the LLM's first sentence (1.20 s) and turning it into speech (1.71 s) take the rest. Even instant speech recognition would miss 2 s.
- Streaming saves 1.2 s there, and 3.2 s with the 14B model.
- At most 2.9% of turns came in under 2 s, for tiny with the 7B model. A faster voice or a shorter opening sentence would help more than a different Whisper.

## The replies

I only checked replies mechanically: not empty, at most 60 words, and mentioning the topic of the detected intent. Between 95.7% and 97.9% pass, depending on the configuration, and every failure is the topic check.

**Passing this check does not make a reply safe.** When callers asked about their cash withdrawal limit, 70 of the 79 replies named an amount, such as "£500 per day". I never gave the models any limits, so every one of those figures is made up. A real assistant would have to take such facts from the bank's systems.

## Ways this could be wrong

- **No human transcripts.** Without them I cannot say how many errors speech recognition really causes. Where Google and Whisper make the same mistake, I count it against the LLM.
- **Debatable labels.** Some calls do not match their label ("I moved house and I wanted to change my address" is labelled ABROAD), and some fit two intents. At 97 to 98% accuracy, this may be a large part of what is left.
- **These calls may be easy.** Speakers recorded short requests for a dataset, one intent each. Real callers ramble, interrupt and change their minds.
- **The models may have seen the data.** MINDS-14 has been public since 2021, so Qwen2.5 or Whisper could have met it in training.
- **Real calls would be slower.** I start the clock when the recording ends. A live system must first notice that the caller has stopped, and must send audio over a network.
- **Timing order.** All 7B configurations ran before the 14B ones. The same Whisper work took longer in the 14B blocks (small: 0.32 s against 0.19 s), and I cannot separate memory pressure from a laptop that has warmed up.
- **One prompt.** I tuned it with the 7B model on development calls and then froze it. A prompt tuned for the 14B model might do better.
- **Reply quality is not measured** beyond the mechanical check above.

## How it was run

- **Data:** the en-US, en-GB and en-AU parts of [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14) (CC-BY-4.0), 1,809 calls at 8 kHz. 360 are for development and 1,449 for evaluation, stratified by intent and locale and frozen in `results/split.csv`.
- **Models:** Whisper tiny, base, small and medium through mlx-whisper; `qwen2.5:7b` and `qwen2.5:14b` through Ollama at temperature 0; Kokoro 82M (Apache-2.0) for the voice.
- **Split run:** the full pipeline on every call would have taken about 31 hours. For the accuracy grid I generate only the intent, which the model writes first. Latency and replies use the 140-call sample. All 1,120 full turns gave the same intent as the grid.

## Reproduce it

This needs a Mac with Apple silicon, Python 3.12 and [Ollama](https://ollama.com). Downloads are about 2.7 GB for the audio, Whisper and Kokoro, plus 13.7 GB for the two LLMs.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull qwen2.5:14b
.venv/bin/python -m src.fetch
```

Answer one call out loud. The [input](docs/demo/call.wav) was made with the macOS `say` command, and the [reply](docs/demo/reply.wav) is the assistant's:

```bash
.venv/bin/python -m src.demo docs/demo/call.wav
```

Run the study. Every step saves as it goes and picks up where it stopped:

```bash
.venv/bin/python -m src.run_stt
.venv/bin/python -m src.run_intents eval
.venv/bin/python -m src.run_latency
.venv/bin/python -m src.evaluate
```

On this laptop the 14B half of the intent grid took about 1 hour 40 minutes and the latency run about 2 hours. The latency run refuses to start on battery, in Low Power Mode or on a busy machine.

The tests use fake models and need no downloads:

```bash
.venv/bin/python -m pytest -q
```

## Layout

- `src/`: audio loading, the three stages, the streaming pipeline, the runs and the evaluation
- `tests/`: metrics against hand-computed values, LLM output parsing, the split, and the pipeline on fake components
- `results/`: every table and figure above, written by `src/evaluate.py`, plus my notes on the errors
- `PROGRESS.md`: working log
