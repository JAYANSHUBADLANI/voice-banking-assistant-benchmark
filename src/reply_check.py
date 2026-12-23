"""Mechanical checks on a reply: non-empty, short enough, mentions the topic.

This says nothing about whether the reply is good advice. The topic words were
fixed before any evaluation reply was generated.
"""

import re

from . import config

TOPIC_WORDS = {
    "ABROAD": ("abroad", "travel", "overseas", "foreign", "country", "countries", "international", "trip", "holiday"),
    "ADDRESS": ("address", "moved", "moving"),
    "APP_ERROR": ("app", "online banking", "website", "log in", "login", "technical"),
    "ATM_LIMIT": ("limit", "withdraw", "withdrawal", "atm"),
    "BALANCE": ("balance", "how much"),
    "BUSINESS_LOAN": ("loan",),
    "CARD_ISSUES": ("card",),
    "CASH_DEPOSIT": ("deposit", "pay in", "paying in", "cheque", "check"),
    "DIRECT_DEBIT": ("direct debit", "debit"),
    "FREEZE": ("freeze", "frozen", "block", "hold", "lock"),
    "HIGH_VALUE_PAYMENT": ("payment", "transfer", "code", "confirm", "verification"),
    "JOINT_ACCOUNT": ("joint", "add"),
    "LATEST_TRANSACTIONS": ("transaction", "payment"),
    "PAY_BILL": ("bill", "payment", "pay"),
}


def check_reply(intent: str, reply: str) -> dict:
    t = reply.lower()
    words = TOPIC_WORDS.get(intent, ())
    out = {
        "nonempty": bool(reply.strip()),
        "short_enough": len(reply.split()) <= config.REPLY_MAX_WORDS,
        # word start is enforced, endings are free, so "transactions" matches "transaction"
        "on_topic": any(re.search(r"\b" + re.escape(w), t) for w in words),
    }
    out["passed"] = all(out.values())
    return out
