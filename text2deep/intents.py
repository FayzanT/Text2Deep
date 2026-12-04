"""The 10 dealership intents from Table 1 of the proposal, and the action Merto takes for each."""

INTENTS: list[str] = [
    "availability",
    "price",
    "book_appointment",
    "reschedule_cancel",
    "trade_in",
    "financing",
    "car_features",
    "talk_to_person",
    "stop_texting",
    "other",
]

# The opt-out intent. Missing it breaks anti-spam law (CASL/TCPA), so its recall is reported separately.
STOP_INTENT = "stop_texting"

INTENT_ACTIONS: dict[str, str] = {
    "availability": "Checks stock and replies",
    "price": "Replies or tells the salesperson",
    "book_appointment": "Books a time",
    "reschedule_cancel": "Moves or cancels the booking",
    "trade_in": "Starts a trade-in quote",
    "financing": "Sends to the finance team",
    "car_features": "Answers from the listing",
    "talk_to_person": "Hands to the salesperson",
    "stop_texting": "Stops all messages",
    "other": "No action needed",
}

LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(INTENTS)}
ID2LABEL: dict[int, str] = {i: name for name, i in LABEL2ID.items()}
STOP_ID: int = LABEL2ID[STOP_INTENT]
