"""Turn the cached runs into every table and figure in results/."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, data, metrics
from .reply_check import check_reply
from .run_intents import SOURCES, load_texts, prompt_hash
from .text import normalise

STAGES = ["stt_s", "llm_ttft_s", "llm_first_sentence_s", "llm_total_s", "tts_first_sentence_s", "tts_full_s",
          "e2e_first_audio_stream_s", "e2e_first_audio_nostream_s"]


def load_predictions(which: str = "eval") -> pd.DataFrame:
    split = data.load_split().set_index("id")
    n = int((split.split == which).sum())
    frames = []
    for model in config.LLMS:
        path = config.CACHE_DIR / f"intent_{which}_{model.replace(':', '-')}_{prompt_hash()}.jsonl"
        d = pd.DataFrame(map(json.loads, path.open()))
        counts = d.groupby("source").id.nunique()
        assert (counts.reindex(SOURCES) == n).all(), f"incomplete run for {model}: {counts.to_dict()}"
        d["llm"] = model
        frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    p["truth"] = p.id.map(split.intent)
    p["correct"] = p.intent == p.truth
    return p[["id", "llm", "source", "text", "truth", "intent", "correct"]]


def disagreement_table(split: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """Word error rate formula, with Google's 1-best text as the reference."""
    ev, rows = split[split.split == "eval"], []
    for size in config.WHISPER_SIZES:
        for loc in ("all",) + config.LOCALES:
            e = ev if loc == "all" else ev[ev.locale == loc]
            refs = [normalise(texts["google_asr"][i]) for i in e.id]
            hyps = [normalise(texts[size][i]) for i in e.id]
            rows.append({"whisper": size, "locale": loc, "calls": len(e), **metrics.corpus_wer(refs, hyps),
                         "identical_calls": float(np.mean([r == h for r, h in zip(refs, hyps)]))})
    return pd.DataFrame(rows)


def grid_table(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (llm, src), g in p.groupby(["llm", "source"], sort=False):
        ci = metrics.bootstrap_acc_f1(g.truth, g.intent, config.INTENTS)
        (lo, hi), (flo, fhi) = ci["accuracy"], ci["macro_f1"]
        rows.append({"llm": llm, "source": src, "n": len(g), "accuracy": g.correct.mean(), "acc_lo": lo, "acc_hi": hi,
                     "macro_f1": metrics.macro_f1(g.truth, g.intent, config.INTENTS), "f1_lo": flo, "f1_hi": fhi,
                     "invalid": int((g.intent == "INVALID").sum())})
    return pd.DataFrame(rows)


def paired_tests(p: pd.DataFrame) -> pd.DataFrame:
    """Every planned comparison, Holm-adjusted together."""
    c = p.pivot(index="id", columns=["llm", "source"], values="correct")
    a, b = config.LLMS
    plan = [("google_vs_whisper", (m, "google_asr"), (m, s)) for m in config.LLMS for s in config.WHISPER_SIZES]
    plan += [("larger_vs_smaller_whisper", (m, big), (m, small)) for m in config.LLMS
             for small, big in zip(config.WHISPER_SIZES, config.WHISPER_SIZES[1:])]
    plan += [("larger_vs_smaller_llm", (b, s), (a, s)) for s in SOURCES]
    rows = []
    for family, x, y in plan:
        d, lo, hi = metrics.paired_diff_ci(c[x], c[y])
        t = metrics.mcnemar_exact(c[x], c[y])
        rows.append({"family": family, "a": " + ".join(x), "b": " + ".join(y), "diff": d, "lo": lo, "hi": hi,
                     "only_a_right": t["b"], "only_b_right": t["c"], "p": t["p"]})
    out = pd.DataFrame(rows)
    out["p_holm"] = metrics.holm(out.p)
    return out


def agreement_table(p: pd.DataFrame, texts: dict) -> pd.DataFrame:
    """Accuracy split by whether Google and Whisper medium wrote the same words.

    Identical output from two unrelated recognisers is very likely correct, so
    errors there are mostly the LLM's or the label's, not speech recognition's.
    """
    agree = {i: normalise(texts["google_asr"][i]) == normalise(texts["medium"][i]) for i in p.id.unique()}
    p = p.assign(asr_agree=p.id.map(agree))
    g = p.groupby(["llm", "source", "asr_agree"], sort=False)
    return g.correct.agg(n="size", accuracy="mean", errors=lambda s: int((~s).sum())).reset_index()


def latency_tables(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d = pd.DataFrame(map(json.loads, (config.CACHE_DIR / f"latency_{prompt_hash()}.jsonl").open()))
    rows, checks = [], []
    for (llm, stt), g in d.groupby(["llm", "stt"], sort=False):
        row = {"llm": llm, "stt": stt, "n": len(g)}
        for s in STAGES:
            v = g[s].dropna()
            row[f"{s}_median"], row[f"{s}_p90"] = v.median(), v.quantile(0.9)
        row["share_in_budget_stream"] = float((g.e2e_first_audio_stream_s <= config.LATENCY_BUDGET_S).mean())
        row["share_in_budget_nostream"] = float((g.e2e_first_audio_nostream_s <= config.LATENCY_BUDGET_S).mean())
        rows.append(row)
        ch = pd.DataFrame([check_reply(i, r) for i, r in zip(g.intent, g.reply)])
        limit = g[g.intent == "ATM_LIMIT"].reply
        checks.append({"llm": llm, "stt": stt, "n": len(g), **ch.mean().to_dict(), "atm_limit_replies": len(limit),
                       # the prompt gives no limits, so any amount stated here is made up
                       "atm_limit_replies_with_amount": int(limit.str.contains("[£$€]|pounds|dollars").sum())})
    grid = p.set_index(["llm", "source", "id"]).intent
    same = [grid[(r.llm, r.stt, r.id)] == r.intent for r in d.itertuples()]
    return pd.DataFrame(rows), pd.DataFrame(checks), {"turns": len(d), "same_intent_as_grid": int(sum(same))}


def figure(grid: pd.DataFrame, lat: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = lat.merge(grid, left_on=["llm", "stt"], right_on=["llm", "source"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axvspan(0, config.LATENCY_BUDGET_S, color="#eef3ee", zorder=0)
    for llm, colour in zip(config.LLMS, ("#2a6fbb", "#c8553d")):
        for mode, filled in (("stream", True), ("nostream", False)):
            g = m[m.llm == llm]
            x = g[f"e2e_first_audio_{mode}_s_median"]
            ax.plot(x, 100 * g.accuracy, "-", color=colour, lw=1, alpha=0.5)
            ax.scatter(x, 100 * g.accuracy, s=48, edgecolor=colour, facecolor=colour if filled else "white", zorder=3,
                       label=f"{llm}, {'streaming' if filled else 'not streaming'}")
            for xi, yi, name in zip(x, 100 * g.accuracy, g.stt) if filled else ():
                ax.annotate(name, (xi, yi), xytext=(-6, 6), ha="right", textcoords="offset points", fontsize=8)
    ax.set_xlim(left=0)
    ax.set_xlabel("Median time from end of call audio to first reply audio (s); shaded = 2 s budget")
    ax.set_ylabel("Intent accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "accuracy_vs_latency.png", dpi=160)


def main() -> None:
    split = data.load_split()
    texts = load_texts(split)
    p = load_predictions()
    save = lambda df, name: df.to_csv(config.RESULTS_DIR / name, index=False, float_format="%.6g")
    save(p, "predictions.csv")
    save(disagreement_table(split, texts), "disagreement_with_google.csv")
    grid = grid_table(p)
    save(grid, "intent_grid.csv")
    save(paired_tests(p), "paired_tests.csv")
    save(agreement_table(p, texts), "accuracy_by_asr_agreement.csv")
    if (config.CACHE_DIR / f"latency_{prompt_hash()}.jsonl").exists():
        lat, checks, consistency = latency_tables(p)
        save(lat, "latency.csv")
        save(checks, "reply_checks.csv")
        (config.RESULTS_DIR / "consistency.json").write_text(json.dumps(consistency, indent=2) + "\n")
        figure(grid, lat)


if __name__ == "__main__":
    main()
