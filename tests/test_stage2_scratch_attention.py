"""Stage 2 tests: from-scratch scaled dot-product attention and BERT verification."""

import inspect
import math

import pytest
import torch

from backend.attention import DEFAULT_SENTENCE, load_bert
from backend.scratch_attention import (
    extract_and_verify_all_layers,
    scaled_dot_product_attention,
)


@pytest.fixture(scope="module")
def bert_bundle():
    """Load bert-base-uncased tokenizer and model once for Stage 2 tests."""
    return load_bert()


def test_scaled_dot_product_attention_manual_math_and_masks():
    # Confirm we do not delegate to PyTorch's built-in attention shortcuts.
    source = inspect.getsource(scaled_dot_product_attention)
    assert "scaled_dot_product_attention(" not in source.split(")", 1)[1]
    assert "MultiheadAttention" not in source

    Q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    K = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    V = torch.tensor([[10.0, 20.0], [30.0, 40.0]])

    output, weights = scaled_dot_product_attention(Q, K, V)

    expected_scores = torch.tensor([[1.0, 0.0], [0.0, 1.0]]) / math.sqrt(2.0)
    expected_weights = torch.softmax(expected_scores, dim=-1)
    expected_output = expected_weights @ V

    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(output, expected_output, atol=1e-6)

    # Boolean mask: block the second key position for all queries.
    bool_mask = torch.tensor([[True, False], [True, False]])
    masked_out, masked_weights = scaled_dot_product_attention(Q, K, V, mask=bool_mask)
    assert torch.allclose(masked_weights[:, 1], torch.zeros(2), atol=1e-6)
    assert torch.allclose(masked_weights[:, 0], torch.ones(2), atol=1e-6)
    assert torch.allclose(masked_out, V[0].unsqueeze(0).expand(2, -1), atol=1e-6)

    # Additive floating-point mask (Hugging Face style): 0.0 keeps, -1e9 masks.
    float_mask = torch.tensor([[0.0, -1e9], [0.0, -1e9]])
    float_out, float_weights = scaled_dot_product_attention(Q, K, V, mask=float_mask)
    assert torch.allclose(float_weights, masked_weights, atol=1e-6)
    assert torch.allclose(float_out, masked_out, atol=1e-6)


def test_scratch_attention_matches_hf_default_sentence(bert_bundle):
    tokenizer, model = bert_bundle
    result = extract_and_verify_all_layers(
        DEFAULT_SENTENCE,
        tokenizer=tokenizer,
        model=model,
        atol=1e-5,
    )

    assert result["tokens"][0] == "[CLS]"
    assert result["tokens"][-1] == "[SEP]"
    assert result["scratch_weights"].shape == (12, 12, len(result["tokens"]), len(result["tokens"]))
    assert result["scratch_head_outputs"].shape == (12, 12, len(result["tokens"]), 64)

    assert result["all_weights_match"] is True
    assert result["all_outputs_match"] is True
    assert torch.allclose(result["scratch_weights"], result["hf_weights"], atol=1e-5)
    assert torch.allclose(result["scratch_head_outputs"], result["hf_head_outputs"], atol=1e-5)


def test_scratch_attention_matches_hf_with_subword_tokens(bert_bundle):
    tokenizer, model = bert_bundle
    sentence = "Unbelievable tokenization handles subwords!"
    result = extract_and_verify_all_layers(
        sentence,
        tokenizer=tokenizer,
        model=model,
        atol=1e-5,
    )

    subwords = [d for d in result["token_details"] if d["is_subword"]]
    assert len(subwords) > 0
    assert result["token_details"][0]["is_cls"] is True
    assert result["token_details"][-1]["is_sep"] is True

    assert result["all_weights_match"] is True
    assert result["all_outputs_match"] is True
    assert torch.allclose(result["scratch_weights"], result["hf_weights"], atol=1e-5)
    assert torch.allclose(result["scratch_head_outputs"], result["hf_head_outputs"], atol=1e-5)
