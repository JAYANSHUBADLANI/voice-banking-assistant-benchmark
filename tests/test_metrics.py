import numpy as np
import pytest

from src import metrics
from src.text import normalise


def test_edit_counts_by_hand():
    assert metrics.edit_counts("a b c".split(), "a x c".split()) == (1, 0, 0)
    assert metrics.edit_counts("a b c".split(), "a c".split()) == (0, 1, 0)
    assert metrics.edit_counts("a c".split(), "a b c".split()) == (0, 0, 1)
    assert metrics.edit_counts([], ["a"]) == (0, 0, 1)


def test_corpus_wer_pools_words():
    # 1 substitution in 4 words, 1 insertion on 1 word: 2 / 5, not the mean of 0.25 and 1
    r = metrics.corpus_wer(["a b c d", "e"], ["a b x d", "e f"])
    assert r["wer"] == pytest.approx(0.4)
    assert (r["sub"], r["del"], r["ins"], r["ref_words"]) == (1, 0, 1, 5)


def test_corpus_wer_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        metrics.corpus_wer(["a"], [])


def test_accuracy_and_macro_f1_by_hand():
    t, p = ["A", "A", "B", "B"], ["A", "B", "B", "INVALID"]
    assert metrics.accuracy(t, p) == 0.5
    # A: tp1 fp0 fn1 -> 2/3. B: tp1 fp1 fn1 -> 1/2
    assert metrics.macro_f1(t, p, ["A", "B"]) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_mcnemar_by_hand():
    a = [1] * 5 + [0] + [1] * 4
    b = [0] * 5 + [1] + [1] * 4
    r = metrics.mcnemar_exact(a, b)
    assert (r["b"], r["c"]) == (5, 1)
    assert r["p"] == pytest.approx(2 * (1 + 6) / 64)
    assert metrics.mcnemar_exact([1, 0], [1, 0])["p"] == 1.0


def test_holm_by_hand():
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_intervals_contain_estimate_and_are_seeded():
    t = np.array(["A"] * 80 + ["B"] * 20)
    p = np.array(["A"] * 100)
    lo, hi = metrics.bootstrap_ci(t, p, metrics.accuracy, n_boot=300)
    assert lo < 0.8 < hi
    assert (lo, hi) == metrics.bootstrap_ci(t, p, metrics.accuracy, n_boot=300)
    d, lo, hi = metrics.paired_diff_ci([1, 1, 0, 1] * 20, [1, 0, 0, 1] * 20, n_boot=300)
    assert d == pytest.approx(0.25) and lo < d < hi


def test_normalise():
    assert normalise("I’d like to PAY, please!") == "i'd like to pay please"
    assert normalise("'hello' - world") == "hello world"


def test_fast_bootstrap_equals_the_plain_one():
    rng = np.random.default_rng(3)
    labels = ["A", "B", "C"]
    t = rng.choice(labels, 90)
    p = np.where(rng.random(90) < 0.7, t, rng.choice(labels + ["INVALID"], 90))
    fast = metrics.bootstrap_acc_f1(t, p, labels, n_boot=200)
    f1 = lambda a, b: metrics.macro_f1(a, b, labels)
    assert fast["accuracy"] == pytest.approx(metrics.bootstrap_ci(t, p, metrics.accuracy, n_boot=200))
    assert fast["macro_f1"] == pytest.approx(metrics.bootstrap_ci(t, p, f1, n_boot=200))
