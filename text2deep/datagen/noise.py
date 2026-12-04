"""Rule-based rewriter that adds the typos, slang and short forms seen in real customer texts.

This is the offline, fully reproducible stand-in for the LLM rewrite step described in the proposal
(see ``llm_rewrite.py`` for the Claude-based version).
"""

from __future__ import annotations

import random
import re

SHORT_FORMS: dict[str, list[str]] = {
    "you": ["u", "ya"],
    "your": ["ur", "yr"],
    "you're": ["ur", "youre"],
    "are": ["r"],
    "tomorrow": ["tmrw", "tmr", "2moro"],
    "please": ["pls", "plz"],
    "thanks": ["thx", "ty", "tnx"],
    "thank you": ["ty", "thank u"],
    "with": ["w", "w/"],
    "what": ["wat", "wut"],
    "what's": ["whats", "wats"],
    "going to": ["gonna"],
    "want to": ["wanna"],
    "got to": ["gotta"],
    "because": ["cuz", "bc"],
    "okay": ["ok", "k"],
    "really": ["rly"],
    "probably": ["prob"],
    "appointment": ["appt"],
    "available": ["avail", "avl"],
    "people": ["ppl"],
    "message": ["msg"],
    "messages": ["msgs"],
    "texting": ["txting"],
    "text": ["txt"],
    "about": ["abt"],
    "before": ["b4"],
    "for": ["4"],
    "to": ["2"],
    "i am": ["im", "i'm"],
    "don't": ["dont"],
    "can't": ["cant"],
    "won't": ["wont"],
    "i'd": ["id"],
    "i'll": ["ill"],
    "kilometers": ["km", "kms"],
    "saturday": ["sat"],
    "friday": ["fri"],
    "monday": ["mon"],
    "financing": ["finance"],
    "trade in": ["trade-in", "tradein"],
}

FILLERS_START = ["", "", "", "um ", "so ", "hey ", "yo ", "sorry ", "quick q ", "ok so "]
FILLERS_END = ["", "", "", " lol", " haha", " ??", "!!", " ...", " 🙏", " 👍", " tho"]

KEYBOARD_NEIGHBOURS = {
    "a": "qs", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh", "h": "gj", "i": "uo",
    "j": "hk", "k": "jl", "l": "k", "m": "n", "n": "bm", "o": "ip", "p": "o", "q": "w", "r": "et",
    "s": "ad", "t": "ry", "u": "yi", "v": "cb", "w": "qe", "x": "zc", "y": "tu", "z": "x",
}


def _apply_short_forms(text: str, rng: random.Random, prob: float) -> str:
    for phrase, options in SHORT_FORMS.items():
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        text = pattern.sub(lambda m: rng.choice(options) if rng.random() < prob else m.group(0), text)
    return text


def _typo(word: str, rng: random.Random) -> str:
    """Apply one keyboard-style typo (swap, drop, double, or neighbour key) to a word."""
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(["swap", "drop", "double", "neighbour"])
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "drop":
        return word[:i] + word[i + 1 :]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    neighbours = KEYBOARD_NEIGHBOURS.get(word[i].lower())
    return word[:i] + rng.choice(neighbours) + word[i + 1 :] if neighbours else word


def noisy_rewrite(text: str, rng: random.Random) -> str:
    """Return an informal rewrite of ``text`` with the same meaning (and therefore the same intent)."""
    out = _apply_short_forms(text, rng, prob=rng.uniform(0.3, 0.9))
    if rng.random() < 0.6:
        out = out.replace("'", "")
    if rng.random() < 0.5:
        out = re.sub(r"[,.](?=\s|$)", "", out)
    words = out.split()
    n_typos = rng.choice([0, 1, 1, 2])
    for _ in range(n_typos):
        if words:
            j = rng.randrange(len(words))
            words[j] = _typo(words[j], rng)
    out = " ".join(words)
    out = rng.choice(FILLERS_START) + out + rng.choice(FILLERS_END)
    style = rng.random()
    if style < 0.08:
        out = out.upper()
    elif style < 0.4:
        out = out[:1].upper() + out[1:]
    return out.strip()
