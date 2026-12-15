"""Stage 1: Load bert-base-uncased, tokenize text, and extract attention tensors."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "bert-base-uncased"
DEFAULT_SENTENCE = "The dog chased the cat because it was excited."


def classify_token(token: str) -> str:
    """Classify a BERT WordPiece token explicitly.

    Distinguishes special structural tokens ([CLS], [SEP], etc.),
    continuation subwords (prefixed with '##'), and standalone word tokens.
    """
    if token == "[CLS]":
        return "cls"
    if token == "[SEP]":
        return "sep"
    if token.startswith("[") and token.endswith("]"):
        return "special"
    if token.startswith("##"):
        return "subword"
    return "word"


def describe_tokens(tokens: list[str], token_ids: list[int]) -> list[dict[str, Any]]:
    """Build per-token metadata with explicit [CLS], [SEP], and ## subword flags."""
    details: list[dict[str, Any]] = []
    for index, (token, token_id) in enumerate(zip(tokens, token_ids)):
        kind = classify_token(token)
        is_subword = kind == "subword"
        is_special = kind in {"cls", "sep", "special"}
        details.append(
            {
                "index": index,
                "token": token,
                "token_id": int(token_id),
                "kind": kind,
                "is_cls": kind == "cls",
                "is_sep": kind == "sep",
                "is_special": is_special,
                "is_subword": is_subword,
                "display_token": token[2:] if is_subword else token,
            }
        )
    return details


def load_bert(model_name: str = MODEL_NAME) -> tuple[Any, Any]:
    """Load pretrained BERT tokenizer and model configured to return attentions.

    Uses eager attention so output_attentions=True always returns explicit
    per-head attention probability matrices on CPU. Checks the local cache
    first so repeated runs stay fast even offline.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager",
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
            attn_implementation="eager",
        )
    model.eval()
    return tokenizer, model


def extract_attention(
    sentence: str,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Tokenize a sentence and run a forward pass to extract BERT attention weights.

    Returns tokens, explicit token metadata, raw per-layer attention tuple,
    the 5D stacked tensor (layers, batch, heads, query_len, key_len), and
    the 4D squeezed tensor (layers, heads, query_len, key_len) for one sentence.
    """
    if tokenizer is None or model is None:
        tokenizer, model = load_bert()

    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    token_details = describe_tokens(tokens, input_ids)

    with torch.no_grad():
        outputs = model(**encoded, output_attentions=True)

    # outputs.attentions is a tuple of 12 tensors, one per encoder layer,
    # each shaped (batch_size=1, num_heads=12, seq_len, seq_len).
    stacked = torch.stack(outputs.attentions, dim=0)
    squeezed = stacked.squeeze(1)

    return {
        "sentence": sentence,
        "tokens": tokens,
        "token_details": token_details,
        "raw_attentions": outputs.attentions,
        "stacked_attentions": stacked,
        "attention_tensor": squeezed,
    }
