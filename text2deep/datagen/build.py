"""Build ``data/dealer_intents.csv``: base messages per intent, each with N informal rewrites.

Usage (from the repository root)::

    python -m text2deep.datagen.build                      # offline rule-based rewrites (default)
    python -m text2deep.datagen.build --rewriter claude    # LLM rewrites, as in the proposal

Output columns: text, intent, source_id, template_id, variant (original | rule | llm), split
(train/val/test/test_seen). All rewrites of one base message share a ``source_id`` and stay in one
split. Val and test hold out whole templates (``template_id``), so no phrasing of a val or test
message is seen in training; test_seen keeps some training-template messages aside for comparison.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from text2deep.data import assign_grouped_splits, check_no_leakage
from text2deep.datagen.noise import noisy_rewrite
from text2deep.datagen.templates import TEMPLATES, decorate, fill
from text2deep.intents import INTENTS
from text2deep.preprocess import normalize


def generate_base_messages(per_intent: int, rng: random.Random) -> list[tuple[str, str, str]]:
    """Return ``per_intent`` unique (text, intent, template_id) base messages for every intent."""
    rows: list[tuple[str, str, str]] = []
    seen_normalized: set[str] = set()
    for intent in INTENTS:
        templates = TEMPLATES[intent]
        # Templates that are identical after normalisation ("STOP" and "stop") share one template id,
        # so the template-grouped split can never put them on both sides of a split.
        first_index: dict[str, int] = {}
        canonical = [first_index.setdefault(normalize(t), i) for i, t in enumerate(templates)]
        made, attempts = 0, 0
        # Cycle through templates so every template is used before any repeats.
        while made < per_intent and attempts < per_intent * 200:
            template_index = attempts % len(templates)
            template = templates[template_index]
            attempts += 1
            text = decorate(fill(template, rng), rng)
            key = normalize(text)
            if key in seen_normalized:
                continue
            seen_normalized.add(key)
            rows.append((text, intent, f"{intent}:{canonical[template_index]:02d}"))
            made += 1
        if made < per_intent:
            print(f"warning: only {made} unique base messages for '{intent}'")
    return rows


def rule_rewrites(text: str, n: int, rng: random.Random) -> list[str]:
    """Return ``n`` distinct noisy rewrites of ``text`` that differ from the original after normalisation."""
    out: list[str] = []
    seen = {normalize(text)}
    for _ in range(n * 20):
        candidate = noisy_rewrite(text, rng)
        key = normalize(candidate)
        if key not in seen:
            seen.add(key)
            out.append(candidate)
        if len(out) == n:
            break
    return out


def llm_rewrites(base: list[tuple[str, str, str]], n: int, model: str, batch_size: int = 25) -> dict[int, list[str]]:
    """Rewrite every base message with Claude (batched); returns source index -> variants."""
    from text2deep.datagen.llm_rewrite import make_client, rewrite_batch

    client = make_client()
    results: dict[int, list[str]] = {}
    for start in range(0, len(base), batch_size):
        chunk = [(i, text, intent) for i, (text, intent, _) in enumerate(base[start : start + batch_size], start)]
        results.update(rewrite_batch(client, chunk, n, model))
        print(f"  rewrote {min(start + batch_size, len(base))}/{len(base)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/dealer_intents.csv")
    parser.add_argument("--per-intent", type=int, default=100, help="base messages per intent")
    parser.add_argument("--rewrites", type=int, default=2, help="informal rewrites per base message")
    parser.add_argument("--rewriter", choices=["rule", "claude"], default="rule")
    parser.add_argument("--claude-model", default="claude-opus-5-5")
    parser.add_argument("--seed", type=int, default=519)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seen-test-ratio", type=float, default=0.10,
                        help="share of training-template base messages held out as test_seen")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base = generate_base_messages(args.per_intent, rng)
    llm_variants = llm_rewrites(base, args.rewrites, args.claude_model) if args.rewriter == "claude" else {}

    records = []
    for source_id, (text, intent, template_id) in enumerate(base):
        row = {"intent": intent, "source_id": source_id, "template_id": template_id}
        records.append({"text": text, **row, "variant": "original"})
        if args.rewriter == "claude" and llm_variants.get(source_id):
            variants, kind = llm_variants[source_id], "llm"
        else:
            variants, kind = rule_rewrites(text, args.rewrites, rng), "rule"
        for v in variants:
            records.append({"text": v, **row, "variant": kind})

    df = pd.DataFrame(records)
    # A rewrite can collide with another base message after normalisation; keep one copy only.
    before = len(df)
    df = df.loc[~df["text"].map(normalize).duplicated()].reset_index(drop=True)
    if len(df) < before:
        print(f"dropped {before - len(df)} duplicate rows after normalisation")
    df = assign_grouped_splits(df, ratios=(0.70, 0.15, 0.15), seen_test_ratio=args.seen_test_ratio,
                               seed=args.split_seed)
    check_no_leakage(df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"wrote {len(df)} rows ({df.source_id.nunique()} base messages, {df.template_id.nunique()} templates)"
          f" to {args.out}")
    print(pd.crosstab(df.intent, df.split, margins=True).to_string())


if __name__ == "__main__":
    main()
