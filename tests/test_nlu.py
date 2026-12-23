from src.nlu import INVALID, FakeNLU, first_sentence, parse_output, partial_reply

GOOD = '{"intent": "PAY_BILL", "reply": "You want to pay a bill. I can help with that."}'


def test_parse_good_and_wrapped():
    want = ("PAY_BILL", "You want to pay a bill. I can help with that.")
    assert parse_output(GOOD) == want
    assert parse_output("Sure:\n```json\n" + GOOD + "\n```") == want
    assert parse_output('{"intent": "pay bill", "reply": "ok"}')[0] == "PAY_BILL"


def test_parse_bad():
    assert parse_output("no json") == (INVALID, "")
    assert parse_output('{"intent": ') == (INVALID, "")
    assert parse_output("[1]") == (INVALID, "")
    assert parse_output('{"intent": "WEATHER", "reply": "hi"}') == (INVALID, "hi")


def test_partial_reply_handles_cuts_and_escapes():
    assert partial_reply('{"intent": "PAY_') == ("", False)
    assert partial_reply('{"reply": "Hello th') == ("Hello th", False)
    assert partial_reply('{"reply": "Say \\"yes\\" now"}') == ('Say "yes" now', True)
    assert partial_reply('{"reply": "cut \\') == ("cut ", False)


def test_first_sentence():
    assert first_sentence("One. Tw", False) == "One."
    assert first_sentence("One.", False) is None  # might still be "1.5"
    assert first_sentence("One.", True) == "One."
    assert first_sentence("", True) is None


def test_intent_only_stops_early_and_matches_full_parse():
    intent, raw, _ = FakeNLU(GOOD).intent_only("x")
    assert intent == parse_output(GOOD)[0]
    assert len(raw) < len(GOOD)
    assert FakeNLU('{"intent": "NOPE", "reply": "x"}').intent_only("x")[0] == INVALID
