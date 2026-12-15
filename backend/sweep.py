"""Stage 7: 12x12 layer-by-head attention sweep across all 144 heads."""

from __future__ import annotations

from typing import Any

import torch

from backend.scratch_attention import compute_attention_tensors

DECIMALS = 4
MAX_TOKENS = 64
NUM_LAYERS = 12
NUM_HEADS = 12


def run_head_sweep(
    sentence: str,
    query_index: int,
    target_indices: list[int],
    tokenizer: Any,
    model: Any,
    source: str = "scratch",
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Sweep all 12x12=144 (layer, head) pairs for query_index -> target_indices.

    Excludes [CLS] and [SEP] from the key axis and renormalizes each query row
    to sum to 1.0 before reading target weights, computing top-10 heads, and
    computing the 144-head baseline mean and standard deviation.
    """
    if not target_indices:
        raise ValueError("target_indices must contain at least 1 token index.")
    if len(target_indices) > 2:
        raise ValueError("target_indices accepts at most 2 token indices.")
    if len(set(target_indices)) != len(target_indices):
        raise ValueError("target_indices must not contain duplicate indices.")

    computed = compute_attention_tensors(
        sentence=sentence,
        tokenizer=tokenizer,
        model=model,
        source=source,
        layer=None,
        max_tokens=max_tokens,
    )

    tokens: list[str] = computed["tokens"]
    details: list[dict[str, Any]] = computed["token_details"]
    weights: torch.Tensor = computed["weights"]  # (12, 12, seq_len, seq_len)
    seq_len = len(tokens)

    if not 0 <= query_index < seq_len:
        raise ValueError(
            f"query_index {query_index} is out of range for sequence length {seq_len}."
        )
    if details[query_index]["is_cls"] or details[query_index]["is_sep"]:
        raise ValueError(
            f"query_index {query_index} points to special token {tokens[query_index]!r}, "
            "which is excluded from sweep analysis."
        )

    for t_idx in target_indices:
        if not 0 <= t_idx < seq_len:
            raise ValueError(
                f"target_index {t_idx} is out of range for sequence length {seq_len}."
            )
        if details[t_idx]["is_cls"] or details[t_idx]["is_sep"]:
            raise ValueError(
                f"target_index {t_idx} points to special token {tokens[t_idx]!r}, "
                "which is excluded from sweep analysis."
            )

    keep_mask = torch.tensor(
        [not (d["is_cls"] or d["is_sep"]) for d in details],
        dtype=torch.bool,
    )

    # Renormalize every (layer, head) query row after dropping [CLS]/[SEP].
    raw_query_rows = weights[:, :, query_index, :]  # (12, 12, seq_len)
    kept_rows = raw_query_rows * keep_mask.float()
    row_sums = kept_rows.sum(dim=-1, keepdim=True)
    renorm_rows = torch.where(row_sums > 0, kept_rows / row_sums, torch.zeros_like(kept_rows))

    entries: list[dict[str, Any]] = []
    for layer_idx in range(NUM_LAYERS):
        for head_idx in range(NUM_HEADS):
            row = renorm_rows[layer_idx, head_idx]
            target_vals = [round(float(row[t_idx].item()), DECIMALS) for t_idx in target_indices]
            entries.append(
                {
                    "layer": layer_idx,
                    "head": head_idx,
                    "renormalized_row_sum": round(float(row.sum().item()), 6),
                    "target_attentions": target_vals,
                }
            )

    per_target: list[dict[str, Any]] = []
    target_grids: list[torch.Tensor] = []

    for t_pos, t_idx in enumerate(target_indices):
        grid = renorm_rows[:, :, t_idx]  # (12, 12)
        target_grids.append(grid)
        flat = grid.reshape(-1)
        mean_val = float(flat.mean().item())
        std_val = float(flat.std(unbiased=False).item())

        all_heads = [
            {
                "layer": l_idx,
                "head": h_idx,
                "attention": round(float(grid[l_idx, h_idx].item()), DECIMALS),
            }
            for l_idx in range(NUM_LAYERS)
            for h_idx in range(NUM_HEADS)
        ]
        all_heads.sort(key=lambda item: item["attention"], reverse=True)

        per_target.append(
            {
                "target_index": t_idx,
                "token": tokens[t_idx],
                "display_token": details[t_idx]["display_token"],
                "mean": round(mean_val, DECIMALS),
                "std": round(std_val, DECIMALS),
                "top_heads": all_heads[:10],
                "grid": [
                    [round(float(grid[l_idx, h_idx].item()), DECIMALS) for h_idx in range(NUM_HEADS)]
                    for l_idx in range(NUM_LAYERS)
                ],
            }
        )

    difference_grid: list[list[float]] | None = None
    max_abs_diff: float | None = None
    if len(target_grids) == 2:
        diff_tensor = target_grids[0] - target_grids[1]
        max_abs_diff = round(float(diff_tensor.abs().max().item()), DECIMALS)
        difference_grid = [
            [round(float(diff_tensor[l_idx, h_idx].item()), DECIMALS) for h_idx in range(NUM_HEADS)]
            for l_idx in range(NUM_LAYERS)
        ]

    return {
        "sentence": sentence,
        "source": source,
        "tokens": tokens,
        "token_details": details,
        "query_index": query_index,
        "query_token": tokens[query_index],
        "query_display_token": details[query_index]["display_token"],
        "target_indices": target_indices,
        "entries": entries,
        "per_target": per_target,
        "difference_grid": difference_grid,
        "max_abs_diff": max_abs_diff,
    }
