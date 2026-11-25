"""Slot-filled templates for the 10 dealership intents.

Each template is a short customer text with ``{slot}`` placeholders. ``fill`` replaces every slot
with a random value, so one template yields many distinct base messages. Templates deliberately
include hard cases near intent boundaries (e.g. "cancel texts" is stop_texting, "stop with the bot
replies and get me a person" is talk_to_person) so the task is not solvable by single keywords.
"""

from __future__ import annotations

import random
import re

SLOT_VALUES: dict[str, list[str]] = {
    "car": [
        "camry", "corolla", "civic", "accord", "rav4", "cr-v", "f-150", "mustang", "model 3",
        "tucson", "elantra", "mazda3", "cx-5", "outback", "wrangler", "silverado", "highlander",
        "sienna", "jetta", "golf", "sportage", "sorento", "rogue", "altima", "escape", "explorer",
        "tacoma", "pilot", "odyssey", "santa fe", "kona", "forester", "crosstrek", "grand cherokee",
        "equinox", "ram 1500", "prius", "ioniq 5", "q5", "3 series",
    ],
    "color": [
        "grey", "gray", "black", "white", "silver", "red", "blue", "dark blue", "green", "pearl white",
        "charcoal", "burgundy",
    ],
    "year": [str(y) for y in range(2014, 2026)],
    "trim": ["le", "se", "xle", "sport", "touring", "ex-l", "limited", "lx", "platinum", "base", "trd", "gt"],
    "day": [
        "today", "tomorrow", "tmrw", "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sat", "sunday", "this weekend", "next week", "fri",
    ],
    "time": [
        "3pm", "10am", "noon", "11:30", "4:30", "after work", "in the morning", "around 2",
        "5pm", "9am", "lunch time", "6pm",
    ],
    "feature": [
        "carplay", "apple carplay", "android auto", "heated seats", "a sunroof", "awd", "a backup camera",
        "remote start", "blind spot monitoring", "leather seats", "a third row", "adaptive cruise control",
        "a heated steering wheel", "navigation", "lane assist", "a tow hitch", "winter tires", "push start",
    ],
    "mileage": ["45,000", "80,000", "120k", "60k", "30,000", "150,000", "95k", "12,000"],
    "price": ["$25k", "$32,500", "$18,000", "$41,999", "$27k", "$22,500", "30 grand", "$35,000", "$15,900"],
    "payment": ["$400", "$350", "$500", "$299", "$450", "$600"],
    "name": [
        "sarah", "james", "priya", "mohammed", "emily", "carlos", "jessica", "kevin", "olivia",
        "rahul", "hannah", "omar", "megan", "daniel", "fatima", "tyler",
    ],
    "phone": ["403-555-0199", "(587) 555-0142", "825 555 0173", "403.555.0110", "+1 403 555 0188"],
    "vin": ["1HGCM82633A004352", "2T1BURHE5JC123456", "5YJ3E1EA7KF317000", "1FTFW1E50JFA12345"],
    "stock": ["4821", "a1173", "t2290", "19044", "u5532"],
    "bank": ["td", "rbc", "scotiabank", "bmo", "cibc", "desjardins", "your bank"],
    "car_ref": [
        "the {color} one", "that {color} {car}", "the {year} {car}", "stock #{stock}",
        "the {car} on your site", "the one i saw online", "the {car} {trim}", "it",
    ],
}

# Secondary slots reuse a primary slot's values (e.g. {day2} draws a second day).
SLOT_ALIASES = {"day2": "day", "time2": "time", "trim2": "trim", "car2": "car", "feature2": "feature"}

TEMPLATES: dict[str, list[str]] = {
    "availability": [
        "is the {color} {year} {car} still available?",
        "still got the {color} one?",
        "do you have any {car}s in stock",
        "is {car_ref} still there",
        "is stock number {stock} still for sale",
        "has the {car} on your website sold yet",
        "any {color} {car} {trim} on the lot right now?",
        "do u still have the {year} {car} with {mileage} km",
        "is vin {vin} still available",
        "saw the {car} online, is it still for sale?",
        "this is {name}, is the {car} you posted still around",
        "do you guys have a {car} {trim} in {color}",
        "when are you getting more {car}s in",
        "any used {car}s under {mileage} km available?",
        "is the {car} listed for {price} still available",
        "any {car} left or did they all sell",
        "did someone buy {car_ref} already",
        "is that {car} still on the lot or is it pending",
        "you still selling the {color} {car}?",
        "looking for a {year} {car}, got any",
        "is the {car} available to see {day}",
        "do you have the {car} in {color} or just {color}",
        "is {car_ref} sold",
    ],
    "price": [
        "whats ur best price out the door",
        "how much for {car_ref}",
        "what's the price on the {year} {car}",
        "can you do {price} on the {car}",
        "is the {price} price negotiable",
        "whats the otd price for the {car} {trim}",
        "any discounts on the {car} this month",
        "are there dealer fees on top of {price}",
        "how much is the {car} after taxes and fees",
        "would you take {price} cash for {car_ref}",
        "why is the {car} priced higher than on autotrader",
        "is that the final price or can you come down",
        "whats the msrp on a {year} {car} {trim}",
        "any rebates or incentives on the {car}",
        "can u match a {price} quote from another dealer",
        "what's the lowest you'd go on {car_ref}",
        "how much is the {car} with the {feature} package",
        "does the {price} include freight and pdi",
        "how much are you asking for {car_ref}",
        "price on the {color} {car}?",
        "is {price} for the {car} firm",
    ],
    "book_appointment": [
        "can i come see it {day} {time}",
        "id like to book a test drive for the {car}",
        "can i test drive the {color} {car} {day}",
        "are you open {day}? want to come by around {time}",
        "book me in for {day} at {time} please",
        "whats your availability {day} for a test drive",
        "can my wife and i come look at the {car} {day}",
        "i want to see {car_ref} in person, when can i come",
        "can we set up a time to check out the {car}",
        "is {time} {day} free to come in",
        "schedule a test drive for me, this is {name}, {phone}",
        "could i swing by {day} {time} to drive the {car}",
        "id like an appointment to look at the {year} {car}",
        "can i book a test drive for {day} or do i just walk in",
        "pencil me in for {day} {time}",
        "can someone show me the {car} {day} {time}",
        "want to drive {car_ref} {day}, does {time} work",
        "can i reserve a time {day} to see the {car}",
    ],
    "reschedule_cancel": [
        "cant make it at {time}, {day} instead?",
        "need to cancel my appointment {day}",
        "can we move my test drive to {day}",
        "something came up, can i reschedule",
        "running late, can we push to {time}",
        "please cancel the {time} appointment for {name}",
        "i won't be able to come {day} anymore",
        "can i change my appointment from {day} to {day2}",
        "cancel my test drive, i bought elsewhere",
        "is it ok if i come {time} instead of {time2}",
        "need to reschedule my {day} visit",
        "my appointment for the {car} needs to be moved",
        "can't come in today, sorry. can we do {day}?",
        "pls cancel my appointment, not coming",
        "could we bump my appointment back an hour",
        "gotta push our {day} meeting, kids are sick",
        "can we do {time2} instead of {time} {day}",
        "need to cancel the test drive on the {car}",
    ],
    "trade_in": [
        "wat would u give me for my {year} {car}",
        "do you take trade ins",
        "how much can i get for my {year} {car} with {mileage} km",
        "i want to trade in my {car}, can you give me a value",
        "would you take my {car} as a trade on {car_ref}",
        "can i trade my {year} {car} toward the {car2}",
        "i still owe money on my {car}, can i still trade it in",
        "whats my {car} worth as a trade",
        "can you appraise my {car} when i come in",
        "my {car} has {mileage} km and some scratches, trade in value?",
        "do you buy cars outright or only trade ins",
        "thinking of trading in my lease {car}",
        "would my {car} cover the down payment",
        "can i get a trade quote for my {color} {year} {car}",
        "what would my {year} {car} {trim} fetch as a trade in",
        "is my {car} worth anything, it has {mileage} km",
        "would you give me {price} for my {car}",
    ],
    "financing": [
        "do u guys do financing w bad credit",
        "what interest rate can i get on the {car}",
        "can i finance the {car} for {payment} a month",
        "whats the monthly payment on {car_ref} over 72 months",
        "do you do leasing on the {car}",
        "i have no credit history, can i still get approved",
        "how much down payment do i need for the {car}",
        "can i get pre approved online",
        "what are your lease rates on a {year} {car} {trim}",
        "is 0% financing available on the {car}",
        "i went bankrupt last year, can you still finance me",
        "what credit score do i need to finance",
        "can i keep the payments under {payment}",
        "do you work with {bank} for car loans",
        "can i get a loan for {price}",
        "how long are your finance terms",
        "im new to canada, can i get car financing",
        "what apr would i get with a 650 credit score",
        "biweekly payments on the {car}?",
    ],
    "car_features": [
        "does it have carplay and heated seats",
        "does the {car} have {feature}",
        "is the {car} {trim} awd or fwd",
        "what's the gas mileage on the {year} {car}",
        "does {car_ref} come with {feature} and {feature2}",
        "how many km on the {car}",
        "has the {car} been in any accidents? got a carfax",
        "what engine does the {car} {trim} have",
        "is the {car} a hybrid",
        "how many seats in the {car}",
        "what's the towing capacity of the {car}",
        "does the {color} {car} come with {feature}",
        "what colors does the {car} come in",
        "is there still warranty on {car_ref}",
        "can you send more pics of the interior of the {car}",
        "whats the difference between the {trim} and {trim2}",
        "does it have remote start? canadian winters lol",
        "how big is the trunk in the {car}",
        "is the {car} manual or automatic",
        "{feature}?",
    ],
    "talk_to_person": [
        "can i just talk to a real person",
        "is this a bot?",
        "can someone call me at {phone}",
        "i want to speak to a salesperson",
        "put me through to the manager",
        "can {name} call me back",
        "id rather talk on the phone, call me",
        "who am i texting with? i want a human",
        "connect me with sales please",
        "is there someone i can speak with directly",
        "i need to talk to someone about my deal",
        "stop with the automated replies and get me a person",
        "can a sales rep text me from their own phone",
        "have {name} reach out to me",
        "i'd like a call back {day}",
        "agent please",
        "representative",
        "am i talking to a robot",
        "give me a call at {phone} when you can",
    ],
    "stop_texting": [
        "pls stop texting me",
        "STOP",
        "stop",
        "unsubscribe",
        "remove me from your list",
        "dont text this number again",
        "opt out",
        "quit messaging me",
        "no more texts please",
        "take me off your contact list",
        "wrong number, stop messaging",
        "i already bought a car, stop contacting me",
        "do not contact me again",
        "cancel texts",
        "leave me alone",
        "please stop sending me messages about the {car}",
        "unsub",
        "stop all messages",
        "not interested anymore, remove my number {phone}",
        "STOP texting me",
        "i never signed up for this, stop",
        "remove {phone} from your list",
    ],
    "other": [
        "ok thanks!",
        "sounds good",
        "who is this",
        "lol",
        "cool",
        "thanks for the info",
        "got it",
        "k",
        "hello?",
        "have a good weekend",
        "sorry wrong chat",
        "will think about it",
        "let me talk to my husband first",
        "ok i'll get back to you",
        "nevermind",
        "thank you {name}!",
        "great, see you then",
        "whats the weather like there",
        "happy holidays!",
        "i'm still deciding",
        "just looking for now",
        "perfect",
        "alright cool",
        "can't talk right now, at work",
        "will let you know",
        "my wife wants to think it over",
        "ok np",
    ],
}

PREFIXES = ["", "", "", "hi ", "hey ", "hello ", "hi there, ", "yo ", "ok ", "quick question, ", "hey {name} here, "]
SUFFIXES = ["", "", "", " thanks", " thx", " please", "!", "?", " asap", " :)", " ty"]

_SLOT = re.compile(r"\{(\w+)\}")


def fill(template: str, rng: random.Random) -> str:
    """Replace every ``{slot}`` with a random value (nested slots such as car_ref are resolved too)."""
    for _ in range(5):  # car_ref values contain slots themselves
        if "{" not in template:
            break
        template = _SLOT.sub(lambda m: rng.choice(SLOT_VALUES[SLOT_ALIASES.get(m.group(1), m.group(1))]), template)
    return template


def decorate(text: str, rng: random.Random) -> str:
    """Add an optional greeting prefix and politeness suffix, shared by all intents (no label leakage)."""
    prefix = fill(rng.choice(PREFIXES), rng)
    suffix = rng.choice(SUFFIXES)
    if suffix in {"!", "?"} and text[-1:] in {"!", "?"}:
        suffix = ""
    return f"{prefix}{text}{suffix}"
