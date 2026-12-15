"""Stage 1 tests: token classification, BERT loading, and attention tensor shapes."""

import pytest
import torch

from backend.attention import (
    DEFAULT_SENTENCE,
    classify_token,
    describe_tokens,
    extract_attention,
    load_bert,
)


@pytest.fixture(scope="module")
def bert_bundle():
    """Load bert-base-uncased tokenizer and model once for this test module."""
    return load_bert()


def test_classify_token_explicit_categories():
    assert classify_token("[CLS]") == "cls"
    assert classify_token("[SEP]") == "sep"
    assert classify_token("[PAD]") == "special"
    assert classify_token("##ing") == "subword"
    assert classify_token("dog") == "word"


def test_describe_tokens_handles_cls_sep_and_subwords():
    tokens = ["[CLS]", "play", "##ful", "[SEP]"]
    token_ids = [101, 2377, 3993, 102]
    details = describe_tokens(tokens, token_ids)

    assert details[0]["is_cls"] is True
    assert details[0]["is_special"] is True
    assert details[0]["is_subword"] is False

    assert details[1]["kind"] == "word"
    assert details[1]["display_token"] == "play"

    assert details[2]["kind"] == "subword"
    assert details[2]["is_subword"] is True
    assert details[2]["display_token"] == "ful"

    assert details[3]["is_sep"] is True
    assert details[3]["is_special"] is True


def test_extract_attention_default_sentence(bert_bundle):
    tokenizer, model = bert_bundle
    result = extract_attention(DEFAULT_SENTENCE, tokenizer=tokenizer, model=model)

    tokens = result["tokens"]
    details = result["token_details"]
    raw_attentions = result["raw_attentions"]
    stacked = result["stacked_attentions"]
    attention_tensor = result["attention_tensor"]

    assert tokens[0] == "[CLS]"
    assert tokens[-1] == "[SEP]"
    assert details[0]["is_cls"] is True
    assert details[-1]["is_sep"] is True

    seq_len = len(tokens)
    assert len(raw_attentions) == 12
    for layer_attn in raw_attentions:
        assert layer_attn.shape == (1, 12, seq_len, seq_len)

    assert stacked.shape == (12, 1, 12, seq_len, seq_len)
    assert attention_tensor.shape == (12, 12, seq_len, seq_len)

    # Every query token's attention weights over key tokens must form a probability distribution.
    assert torch.all(attention_tensor >= 0)
    row_sums = attention_tensor.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_extract_attention_with_subword_tokens(bert_bundle):
    tokenizer, model = bert_bundle
    result = extract_attention("Unbelievable tokenization!", tokenizer=tokenizer, model=model)

    subword_items = [d for d in result["token_details"] if d["is_subword"]]
    assert len(subword_items) > 0
    for item in subword_items:
        assert item["token"].startswith("##")
        assert item["kind"] == "subword"
        assert item["display_token"] == item["token"][2:]
