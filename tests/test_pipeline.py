import pytest

from src.nlu import INVALID, FakeNLU
from src.pipeline import run_turn
from src.reply_check import TOPIC_WORDS, check_reply
from src import config
from src.stt import FakeSTT
from src.tts import FakeTTS

RAW = '{"intent": "BALANCE", "reply": "You want your balance. ' + "Please hold while I check it for you. " * 3 + '"}'


def test_turn_end_to_end_with_fakes():
    r = run_turn(None, FakeSTT("what is my balance", 0.01), FakeNLU(RAW, delay_s=0.005), FakeTTS(0.01))
    assert r["intent"] == "BALANCE" and r["asr_text"] == "what is my balance"
    assert r["llm_ttft_s"] <= r["llm_first_sentence_s"] <= r["llm_total_s"]
    assert r["e2e_first_audio_stream_s"] < r["e2e_first_audio_nostream_s"]
    assert r["e2e_first_audio_stream_s"] == pytest.approx(r["stt_s"] + r["first_audio_stream_s"])


def test_unparsable_output_gives_no_audio():
    r = run_turn(None, FakeSTT("x"), FakeNLU("sorry"), FakeTTS())
    assert r["intent"] == INVALID
    assert r["e2e_first_audio_stream_s"] is None and r["e2e_first_audio_nostream_s"] is None


def test_reply_check():
    assert set(TOPIC_WORDS) == set(config.INTENTS)
    assert check_reply("BALANCE", "I can check your balance.")["passed"]
    assert not check_reply("BALANCE", "")["passed"]
    assert not check_reply("BALANCE", "I can help with your loan.")["on_topic"]
    assert not check_reply("BALANCE", "balance " * 61)["short_enough"]
    assert not check_reply(INVALID, "hello")["passed"]
