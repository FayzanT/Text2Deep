"""Optional LLM rewrite step (proposal: "use an LLM to rewrite each example 2 to 3 times").

Uses the Anthropic Python SDK. Credentials are read from the environment (ANTHROPIC_API_KEY or an
``ant auth login`` profile). Every rewrite still needs a human label check, as the proposal states.
"""

from __future__ import annotations

import json

SYSTEM_PROMPT = """You rewrite short SMS messages that customers send to car dealerships.
For each message, write informal variants a real customer might text: typos, slang, short forms
(u, ur, tmrw, pls, w/), missing punctuation, lowercase. Each variant must keep the exact same
meaning and request as the original, so it belongs to the same intent. Keep any car models,
prices, times, names and phone numbers. Do not add new requests."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "rewrites": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "variants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "variants"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["rewrites"],
    "additionalProperties": False,
}


def rewrite_batch(client, messages: list[tuple[int, str, str]], n_variants: int, model: str) -> dict[int, list[str]]:
    """Ask Claude for ``n_variants`` rewrites of each (id, text, intent) message; returns id -> variants."""
    import anthropic  # imported lazily so the rest of the project does not need the SDK

    listing = "\n".join(json.dumps({"id": i, "text": t, "intent": intent}) for i, t, intent in messages)
    prompt = f"Write {n_variants} different variants for each message below.\n\n{listing}"
    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": REWRITE_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIStatusError as err:  # the SDK already retries 429/5xx twice
        raise RuntimeError(f"Claude API error {err.status_code}: {err.message}") from err
    if response.stop_reason == "refusal":
        return {}
    text = "".join(block.text for block in response.content if block.type == "text")
    parsed = json.loads(text)
    return {item["id"]: [v for v in item["variants"] if v.strip()][:n_variants] for item in parsed["rewrites"]}


def make_client():
    """Create an Anthropic client from environment credentials."""
    import anthropic

    return anthropic.Anthropic()
