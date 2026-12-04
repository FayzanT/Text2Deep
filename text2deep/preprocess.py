"""Text normalisation shared by every model (proposal, "Dataset" section).

Steps: lowercase, replace personal or volatile values with tags (<NAME>, <PHONE>, <PRICE>,
<VIN>, <EMAIL>), and collapse whitespace. Tags are upper-case so they cannot collide with
lower-cased words. All models (TF-IDF, scratch models, DistilBERT) see the same normalised text,
which keeps the comparison fair.
"""

from __future__ import annotations

import re

# First names that are not also common English words (we leave out "will", "mark", "may", etc.
# because masking them would destroy real content).
NAME_GAZETTEER: frozenset[str] = frozenset(
    """
    aaliyah aaron adam ahmed aisha alex alexander ali alice amanda amir andrea andrew angela anna
    anthony arjun ashley ava benjamin brandon brian brittany caleb carlos charlotte chen chris
    christopher daniel david deepak diego dmitri elena elijah emily emma ethan fatima fayzan
    gabriel hannah harpreet hassan isabella jacob james jasmine jason jennifer jessica john
    jonathan joseph joshua julia justin karen kevin kyle laura liam linda lucas manpreet maria
    matthew megan mei mohammed muhammad muneeb nathan nicole noah olivia omar priya rahul rajesh
    rebecca robert rohan ryan samantha sarah sean simran sofia sophia stephanie steven tyler
    vanessa victoria wei william youssef yusuf zainab zoe
    """.split()
)

_ENTITY_PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")  # Bitext placeholders such as {{Order Number}}
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_VIN = re.compile(r"\b(?=[a-hj-npr-z0-9]*\d)(?=[a-hj-npr-z0-9]*[a-hj-npr-z])[a-hj-npr-z0-9]{17}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
_PRICE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?k\b)?"  # $25,000  $25k  $399.99
    r"|\b\d+(?:\.\d+)?\s?k\b(?!\s?(?:km|kms|kilometers|miles|mi)\b)"  # 25k (but not "80k km")
    r"|\b\d[\d,]*\s?(?:dollars|bucks|grand)\b"  # 30 grand, 500 bucks
)
_NAME = re.compile(r"\b(?:" + "|".join(sorted(NAME_GAZETTEER, key=len, reverse=True)) + r")\b")
_WHITESPACE = re.compile(r"\s+")

TAGS = ("<NAME>", "<PHONE>", "<PRICE>", "<VIN>", "<EMAIL>", "<ENTITY>")


def normalize(text: str) -> str:
    """Return the normalised form of one customer message.

    >>> normalize("Hi, I'm Sarah. Is VIN 1HGCM82633A004352 still $25k? Call 403-555-0199")
    "hi, i'm <NAME>. is vin <VIN> still <PRICE>? call <PHONE>"
    """
    # Known quirk, kept so the committed results stay reproducible: Bitext placeholders become
    # <ENTITY> before lower-casing, so they reach the models as "<entity>". It is consistent for every
    # run and only appears in Bitext stage-1 texts (dealer texts have no {{...}} placeholders).
    text = _ENTITY_PLACEHOLDER.sub(" <ENTITY> ", str(text))
    text = text.lower()
    text = _EMAIL.sub("<EMAIL>", text)
    text = _VIN.sub("<VIN>", text)
    text = _PHONE.sub("<PHONE>", text)
    text = _PRICE.sub("<PRICE>", text)
    text = _NAME.sub("<NAME>", text)
    return _WHITESPACE.sub(" ", text).strip()


_TOKEN = re.compile(r"<[A-Z]+>|[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def word_tokenize(normalized_text: str) -> list[str]:
    """Split normalised text into word, tag, and single-symbol tokens (used by the scratch models)."""
    return _TOKEN.findall(normalized_text)
