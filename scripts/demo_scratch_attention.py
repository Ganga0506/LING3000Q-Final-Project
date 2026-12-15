"""Stage 2 walkthrough: step-by-step scaled dot-product attention for layer 5, head 3."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.attention import DEFAULT_SENTENCE, load_bert
from backend.scratch_attention import scaled_dot_product_attention, split_into_heads

LAYER_IDX = 5
HEAD_IDX = 3


def main() -> None:
    sentence = " ".join(sys.argv[1:]).strip() or DEFAULT_SENTENCE
    tokenizer, model = load_bert()

    encoded = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())

    # Capture Hugging Face's raw context output (weighted sum of V) for layer 5.
    hf_context: dict[str, torch.Tensor] = {}

    def capture_context(_module, _inputs, output):
        hf_context["concat_output"] = output[0].detach().clone()

    hook = model.encoder.layer[LAYER_IDX].attention.self.register_forward_hook(capture_context)
    try:
        with torch.no_grad():
            outputs = model(**encoded, output_attentions=True, output_hidden_states=True)
    finally:
        hook.remove()

    # Step 1: Grab the hidden states entering encoder layer 5 (shape: 1 x seq_len x 768).
    hidden_in = outputs.hidden_states[LAYER_IDX]
    self_attn = model.encoder.layer[LAYER_IDX].attention.self

    print(f"Sentence: {sentence!r}")
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"Inspecting Layer {LAYER_IDX}, Head {HEAD_IDX} (0-indexed)\n")
    print(f"1. Hidden states entering layer {LAYER_IDX}: shape={tuple(hidden_in.shape)}")

    with torch.no_grad():
        # Step 2: Project the 768-dim token vectors through BERT's learned W_Q, W_K, W_V matrices.
        # Each linear layer outputs a 768-dim vector per token containing all 12 heads packed together.
        q_full = self_attn.query(hidden_in)
        k_full = self_attn.key(hidden_in)
        v_full = self_attn.value(hidden_in)

        # Step 3: Split the 768-dim vectors into 12 separate 64-dim heads (12 x 64 = 768),
        # then select head 3 so Q, K, V each have shape (seq_len, 64).
        Q = split_into_heads(q_full, num_heads=12)[0, HEAD_IDX]
        K = split_into_heads(k_full, num_heads=12)[0, HEAD_IDX]
        V = split_into_heads(v_full, num_heads=12)[0, HEAD_IDX]

    print(f"2. Q shape (after split to head {HEAD_IDX}): {tuple(Q.shape)}")
    print(f"   K shape (after split to head {HEAD_IDX}): {tuple(K.shape)}")
    print(f"   V shape (after split to head {HEAD_IDX}): {tuple(V.shape)}")

    # Step 4: Compute raw similarity scores Q K^T between every query token and every key token.
    # Multiplying (seq_len, 64) by (64, seq_len) produces a (seq_len, seq_len) score grid.
    raw_scores = torch.matmul(Q, K.transpose(-2, -1))
    print(f"3. Raw scores (Q @ K^T) shape:              {tuple(raw_scores.shape)}")

    # Step 5: Divide by sqrt(d_k) = sqrt(64) = 8.0 so the dot products stay well-scaled
    # and do not push softmax into extreme 0/1 saturation.
    d_k = Q.size(-1)
    scaled_scores = raw_scores / math.sqrt(d_k)
    print(f"4. Scaled scores (/ sqrt({d_k})={math.sqrt(d_k):.1f}) shape: {tuple(scaled_scores.shape)}")

    # Step 6: Apply softmax across the key dimension (dim=-1) so each query row sums to 1.0.
    weights = torch.softmax(scaled_scores, dim=-1)
    print(f"5. Softmaxed attention weights shape:       {tuple(weights.shape)}")

    # Step 7: Multiply the attention weights (seq_len, seq_len) by V (seq_len, 64)
    # to build each token's new 64-dim context vector as a weighted average of V rows.
    output = torch.matmul(weights, V)
    print(f"6. Head output (weights @ V) shape:         {tuple(output.shape)}")

    # Cross-check against our reusable scaled_dot_product_attention() and Hugging Face.
    fn_output, fn_weights = scaled_dot_product_attention(Q, K, V)
    hf_weights = outputs.attentions[LAYER_IDX][0, HEAD_IDX]
    hf_head_output = (
        hf_context["concat_output"][0].view(len(tokens), 12, 64).transpose(0, 1)[HEAD_IDX]
    )

    assert torch.allclose(weights, fn_weights, atol=1e-6)
    assert torch.allclose(output, fn_output, atol=1e-6)

    weights_match = torch.allclose(weights, hf_weights, atol=1e-5)
    output_match = torch.allclose(output, hf_head_output, atol=1e-5)
    max_w_diff = (weights - hf_weights).abs().max().item()
    max_o_diff = (output - hf_head_output).abs().max().item()

    print("\nVerification against Hugging Face (atol=1e-5):")
    print(f"  Weights match:     {weights_match} (max |diff| = {max_w_diff:.2e})")
    print(f"  Head output match: {output_match} (max |diff| = {max_o_diff:.2e})")


if __name__ == "__main__":
    main()
