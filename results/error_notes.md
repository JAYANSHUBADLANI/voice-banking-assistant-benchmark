# Reading the errors

These notes come from reading the text each recogniser produced next to the dataset label. I did not listen to the audio, so "what was said" is my inference from comparing the texts.

## Whisper text failed, Google text succeeded

I read all 23 evaluation calls where the 7B model was right on the Google text and wrong on Whisper small or medium (19 failed with small, 9 with medium, 5 with both).

| Pattern | Examples (Google text, then Whisper text) |
|---|---|
| The one word that carries the intent is misheard | "existing loan" became "existing lawn"; "direct debits" became "direct evidence" (small) and "direct inputs" (medium); "card abroad" became "Cardboard" (medium) |
| Very short calls leave nothing else to go on | "freeze my card" became "Phrase my card" (medium); "new loan" became "You learn" (both) |
| "card" becomes "car" or "code" | "activating my scars" (Google) and "activating my code" (small); "my car has declined" (small) |
| Whisper text looks usable, the LLM still picks another intent | "I'm trying to pay something with my card. It doesn't seem to work" was read as APP_ERROR (small and medium); "I need to make a payment, an overdue payment" as HIGH_VALUE_PAYMENT (medium) |

## The reverse: Google text failed, Whisper medium succeeded

This happened 29 times with the 7B model, against 9 the other way. Google's text often loses whole phrases or replaces them: "Five Nights at Freddy's my car seats" where Whisper has "I'd like to freeze my card please", and "I want I know about a new line" where Whisper has "I want to find out about a new loan".

## Wrong on every text source

The 14B model is wrong on all five texts for 13 calls. Reading them, speech recognition explains almost none:

- "I moved house and I wanted to change my address" is labelled ABROAD. So is a question about paying in a paper cheque, and one about changing a payment due tomorrow.
- Four calls about transferring money are labelled CASH_DEPOSIT. No intent in the list covers transfers, and the model chose PAY_BILL.
- One call is only "Okay, thank you", labelled LATEST_TRANSACTIONS.
- "Why was my payment declined?" is labelled CARD_ISSUES, but the caller never mentions a card.
- One caller reports unknown transactions and asks for the account to be frozen, so two intents fit.

For these calls the ceiling is set by the labels and by overlapping intents, not by the models.
