"""Model B: pretrained DistilBERT [3] from Hugging Face [7] with a new 10-intent output layer.

Reused: the pretrained ``distilbert-base-uncased`` encoder and its tokenizer.
Our own: masked mean pooling, the new head, and the two training regimes (full fine-tuning vs
frozen encoder / head-only). Mean pooling is used instead of the [CLS] vector because DistilBERT
has no next-sentence objective, so its [CLS] vector is not trained as a sentence summary; this
matters most for the frozen-encoder ablation, and it keeps pooling identical to Model A.
"""

from __future__ import annotations

import torch

from text2deep.models.base import IntentClassifier, masked_mean_pool


class DistilBertClassifier(IntentClassifier):
    """DistilBERT encoder -> masked mean pool -> dropout -> linear head."""

    def __init__(self, num_classes: int, pretrained_name: str = "distilbert-base-uncased", dropout: float = 0.1,
                 freeze_encoder: bool = False, encoder=None):
        from transformers import AutoModel

        encoder = encoder if encoder is not None else AutoModel.from_pretrained(pretrained_name)
        super().__init__(hidden_size=encoder.config.hidden_size, num_classes=num_classes, head_dropout=dropout)
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        """Keep a frozen encoder in eval mode (no dropout) so its features are deterministic."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return masked_mean_pool(hidden, attention_mask)


def make_hf_encode_fn(tokenizer, max_len: int):
    """Wrap a Hugging Face tokenizer into the project's ``EncodeFn`` interface (pad/cut to max_len)."""

    def encode(texts: list[str]) -> dict[str, torch.Tensor]:
        enc = tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    return encode
