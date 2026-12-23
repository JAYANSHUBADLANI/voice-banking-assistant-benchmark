import pandas as pd

from src import config, data
from src.run_latency import latency_ids


def test_committed_split_is_sound():
    s = data.load_split()
    assert len(s) == 1809 and s.id.is_unique
    assert s.split.value_counts().to_dict() == {"eval": 1449, "dev": 360}
    assert set(s.intent) == set(config.INTENTS)
    assert set(s[s.split == "dev"].intent) == set(config.INTENTS)


def test_split_is_reproducible_from_the_manifest():
    s = data.load_split()
    again = data.make_split(s.drop(columns="split"))
    pd.testing.assert_series_equal(again.split, s.split, check_dtype=False)


def test_latency_sample_is_balanced_eval_only_and_fixed():
    s = data.load_split()
    ids = latency_ids(s)
    picked = s[s.id.isin(ids)]
    assert len(ids) == len(set(ids)) == 140
    assert set(picked.split) == {"eval"}
    assert set(picked.intent.value_counts()) == {10}
    assert ids == latency_ids(s)
