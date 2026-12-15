"""Stage 2: Scaled dot-product attention implemented from scratch in PyTorch."""

from __future__ import annotations

import math
from typing import Any

import torch

from backend.attention import describe_tokens, load_bert


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V manually.

    Args:
        Q: Query tensor of shape (..., seq_len_q, d_k).
        K: Key tensor of shape (..., seq_len_k, d_k).
        V: Value tensor of shape (..., seq_len_k, d_v).
        mask: Optional mask broadcastable to (..., seq_len_q, seq_len_k).
            - Boolean tensor: True keeps the position, False masks it out.
            - Integer tensor: 1 keeps the position, 0 masks it out.
            - Floating-point tensor: additive mask added before softmax
              (0.0 to keep, large negative / -inf to mask).

    Returns:
        (output, weights):
            output: Weighted sum of V with shape (..., seq_len_q, d_v).
            weights: Attention probabilities with shape (..., seq_len_q, seq_len_k).
    """
    d_k = Q.size(-1)

    # 1. Raw similarity scores between every query token and every key token.
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # 2. Scale down by sqrt(d_k) so dot products do not grow too large and
    #    push softmax into flat regions with tiny gradients.
    scaled_scores = scores / math.sqrt(d_k)

    # 3. Apply optional mask before softmax so masked positions get weight 0.
    if mask is not None:
        if mask.dtype == torch.bool:
            scaled_scores = scaled_scores.masked_fill(~mask, float("-inf"))
        elif mask.dtype.is_floating_point:
            scaled_scores = scaled_scores + mask
        else:
            scaled_scores = scaled_scores.masked_fill(mask == 0, float("-inf"))

    # 4. Normalize each query row into a probability distribution over keys.
    weights = torch.softmax(scaled_scores, dim=-1)

    # 5. Mix value vectors according to the attention probabilities.
    output = torch.matmul(weights, V)
    return output, weights


def split_into_heads(tensor: torch.Tensor, num_heads: int = 12) -> torch.Tensor:
    """Split a (batch, seq_len, hidden_size) tensor into (batch, heads, seq_len, head_dim)."""
    batch_size, seq_len, hidden_size = tensor.shape
    head_dim = hidden_size // num_heads
    return tensor.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)


def compute_layer_attention_from_scratch(
    hidden_states: torch.Tensor,
    self_attn_module: Any,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run BERT's W_Q, W_K, W_V projections and our from-scratch attention on all heads.

    Args:
        hidden_states: Tensor of shape (1, seq_len, 768) entering a BERT layer.
        self_attn_module: model.encoder.layer[l].attention.self (BertSelfAttention).
        attention_mask: Optional mask broadcastable to (seq_len, seq_len).

    Returns:
        Dictionary with per-head Q, K, V of shape (12, seq_len, 64),
        per-head attention weights (12, seq_len, seq_len),
        per-head context outputs (12, seq_len, 64),
        and concatenated context output (seq_len, 768).
    """
    num_heads = self_attn_module.num_attention_heads

    with torch.no_grad():
        # Apply BERT's actual learned linear projections: 768 -> 768.
        q_full = self_attn_module.query(hidden_states)
        k_full = self_attn_module.key(hidden_states)
        v_full = self_attn_module.value(hidden_states)

    # Reshape (1, seq_len, 768) -> (12, seq_len, 64) for a single sentence.
    q_heads = split_into_heads(q_full, num_heads).squeeze(0)
    k_heads = split_into_heads(k_full, num_heads).squeeze(0)
    v_heads = split_into_heads(v_full, num_heads).squeeze(0)

    head_outputs: list[torch.Tensor] = []
    head_weights: list[torch.Tensor] = []
    for head_idx in range(num_heads):
        out_h, weights_h = scaled_dot_product_attention(
            q_heads[head_idx],
            k_heads[head_idx],
            v_heads[head_idx],
            mask=attention_mask,
        )
        head_outputs.append(out_h)
        head_weights.append(weights_h)

    per_head_outputs = torch.stack(head_outputs, dim=0)  # (12, seq_len, 64)
    per_head_weights = torch.stack(head_weights, dim=0)  # (12, seq_len, seq_len)

    # Concatenate the 12 heads back into (seq_len, 768), matching BertSelfAttention.
    concat_output = per_head_outputs.transpose(0, 1).contiguous().view(hidden_states.size(1), -1)

    return {
        "Q_heads": q_heads,
        "K_heads": k_heads,
        "V_heads": v_heads,
        "head_outputs": per_head_outputs,
        "head_weights": per_head_weights,
        "concat_output": concat_output,
    }


def extract_and_verify_all_layers(
    sentence: str,
    tokenizer: Any | None = None,
    model: Any | None = None,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare from-scratch attention against Hugging Face across all 12 layers x 12 heads.

    Uses forward hooks on each layer's BertSelfAttention module to capture the
    library's raw context output (the weighted sum of V before BertSelfOutput).
    """
    if tokenizer is None or model is None:
        tokenizer, model = load_bert()

    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    token_details = describe_tokens(tokens, input_ids)

    hf_context_outputs: dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            # BertSelfAttention returns (attn_output, attn_weights) with shape (1, seq_len, 768).
            hf_context_outputs[layer_idx] = output[0].detach().clone()

        return hook

    for layer_idx, layer in enumerate(model.encoder.layer):
        hooks.append(layer.attention.self.register_forward_hook(make_hook(layer_idx)))

    try:
        with torch.no_grad():
            outputs = model(
                **encoded,
                output_attentions=True,
                output_hidden_states=True,
            )
    finally:
        for handle in hooks:
            handle.remove()

    # Build a boolean keep-mask if any padding exists; None when all tokens are active.
    attn_mask_1d = encoded["attention_mask"][0]
    scratch_mask = None if torch.all(attn_mask_1d == 1) else attn_mask_1d.bool().unsqueeze(0)

    num_layers = len(model.encoder.layer)
    num_heads = model.config.num_attention_heads

    scratch_weights_layers: list[torch.Tensor] = []
    scratch_outputs_layers: list[torch.Tensor] = []
    hf_per_head_outputs_layers: list[torch.Tensor] = []
    max_weight_diff = 0.0
    max_output_diff = 0.0
    all_weights_match = True
    all_outputs_match = True

    for layer_idx in range(num_layers):
        # outputs.hidden_states[l] is the tensor entering encoder layer l.
        layer_input = outputs.hidden_states[layer_idx]
        self_attn = model.encoder.layer[layer_idx].attention.self

        scratch = compute_layer_attention_from_scratch(
            layer_input,
            self_attn,
            attention_mask=scratch_mask,
        )

        hf_weights = outputs.attentions[layer_idx].squeeze(0)  # (12, seq_len, seq_len)
        hf_concat_out = hf_context_outputs[layer_idx].squeeze(0)  # (seq_len, 768)
        hf_per_head_out = (
            hf_concat_out.view(len(tokens), num_heads, -1).transpose(0, 1).contiguous()
        )  # (12, seq_len, 64)

        weight_diff = (scratch["head_weights"] - hf_weights).abs().max().item()
        output_diff = (scratch["head_outputs"] - hf_per_head_out).abs().max().item()
        max_weight_diff = max(max_weight_diff, weight_diff)
        max_output_diff = max(max_output_diff, output_diff)

        if not torch.allclose(scratch["head_weights"], hf_weights, atol=atol):
            all_weights_match = False
        if not torch.allclose(scratch["head_outputs"], hf_per_head_out, atol=atol):
            all_outputs_match = False

        scratch_weights_layers.append(scratch["head_weights"])
        scratch_outputs_layers.append(scratch["head_outputs"])
        hf_per_head_outputs_layers.append(hf_per_head_out)

    return {
        "sentence": sentence,
        "tokens": tokens,
        "token_details": token_details,
        "scratch_weights": torch.stack(scratch_weights_layers, dim=0),
        "hf_weights": torch.stack(outputs.attentions, dim=0).squeeze(1),
        "scratch_head_outputs": torch.stack(scratch_outputs_layers, dim=0),
        "hf_head_outputs": torch.stack(hf_per_head_outputs_layers, dim=0),
        "all_weights_match": all_weights_match,
        "all_outputs_match": all_outputs_match,
        "max_weight_diff": max_weight_diff,
        "max_output_diff": max_output_diff,
    }


def compute_attention_tensors(
    sentence: str,
    tokenizer: Any,
    model: Any,
    source: str = "scratch",
    layer: int | None = None,
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Compute attention weights using either from-scratch or Hugging Face attention.

    Validates that the tokenized sentence does not exceed max_tokens (including
    [CLS] and [SEP]). If layer is given, computes/returns (12, seq_len, seq_len)
    for that layer; otherwise returns (12, 12, seq_len, seq_len) for all layers.
    """
    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"][0].tolist()
    if len(input_ids) > max_tokens:
        raise ValueError(
            f"Sentence produces {len(input_ids)} WordPiece tokens, "
            f"which exceeds the maximum of {max_tokens} tokens."
        )

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    token_details = describe_tokens(tokens, input_ids)

    if source == "huggingface":
        with torch.no_grad():
            outputs = model(**encoded, output_attentions=True)
        if layer is not None:
            weights = outputs.attentions[layer].squeeze(0)
        else:
            weights = torch.stack(outputs.attentions, dim=0).squeeze(1)
    elif source == "scratch":
        with torch.no_grad():
            outputs = model(**encoded, output_hidden_states=True)
        attn_mask_1d = encoded["attention_mask"][0]
        scratch_mask = None if torch.all(attn_mask_1d == 1) else attn_mask_1d.bool().unsqueeze(0)

        if layer is not None:
            scratch = compute_layer_attention_from_scratch(
                outputs.hidden_states[layer],
                model.encoder.layer[layer].attention.self,
                attention_mask=scratch_mask,
            )
            weights = scratch["head_weights"]
        else:
            layer_weights = [
                compute_layer_attention_from_scratch(
                    outputs.hidden_states[layer_idx],
                    model.encoder.layer[layer_idx].attention.self,
                    attention_mask=scratch_mask,
                )["head_weights"]
                for layer_idx in range(len(model.encoder.layer))
            ]
            weights = torch.stack(layer_weights, dim=0)
    else:
        raise ValueError(f"Unsupported attention source: {source!r}")

    return {
        "sentence": sentence,
        "tokens": tokens,
        "token_details": token_details,
        "weights": weights,
    }
