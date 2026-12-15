"""Stage 6: Contextual embedding comparison and from-scratch 2D PCA via SVD."""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F

NUM_HIDDEN_LAYERS = 13  # 0 = input embeddings, 1..12 = encoder layers
MIN_SENTENCES = 2
MAX_SENTENCES = 8
MAX_TOKENS = 64
SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}
DECIMALS = 4


def _round_nested(data: Any, decimals: int = DECIMALS) -> Any:
    if isinstance(data, list):
        return [_round_nested(item, decimals) for item in data]
    return round(float(data), decimals)


def find_target_token_occurrences(
    sentence: str,
    target_word: str,
    tokenizer: Any,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Locate all token-index spans for target_word in sentence without matching [CLS]/[SEP].

    Returns a dictionary containing tokenized inputs (without offset_mapping),
    token strings, and a list of occurrence spans (each a list of token indices).
    """
    clean_sentence = sentence.strip()
    if not clean_sentence:
        raise ValueError("Each sentence must be non-empty.")

    clean_target = target_word.strip()
    if not clean_target:
        raise ValueError("target_word must not be empty.")
    if clean_target.upper() in SPECIAL_TOKENS:
        raise ValueError(
            f"Special token {clean_target!r} cannot be selected as a target word."
        )

    encoded = tokenizer(
        clean_sentence,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    input_ids = encoded["input_ids"][0].tolist()
    if len(input_ids) > max_tokens:
        raise ValueError(
            f"Sentence produces {len(input_ids)} WordPiece tokens, "
            f"which exceeds the maximum of {max_tokens} tokens."
        )

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    offsets = encoded["offset_mapping"][0].tolist()

    # Match standalone occurrences of target_word in the original text (case-insensitive).
    pattern = re.compile(rf"(?i)(?<!\w){re.escape(clean_target)}(?!\w)")
    occurrences: list[list[int]] = []

    for match in pattern.finditer(clean_sentence):
        span_start, span_end = match.span()
        token_indices = [
            idx
            for idx, ((tok_start, tok_end), token) in enumerate(zip(offsets, tokens))
            if token not in SPECIAL_TOKENS
            and tok_end > tok_start
            and max(tok_start, span_start) < min(tok_end, span_end)
        ]
        if token_indices:
            occurrences.append(token_indices)

    # Fallback for non-word tokens (e.g., punctuation) using exact non-special token match.
    if not occurrences:
        lowered = clean_target.lower()
        for idx, (token, (tok_start, tok_end)) in enumerate(zip(tokens, offsets)):
            if token not in SPECIAL_TOKENS and tok_end > tok_start and token == lowered:
                occurrences.append([idx])

    if not occurrences:
        raise ValueError(
            f"Target word {clean_target!r} was not found in sentence {clean_sentence!r}. "
            f"Matching positions: none (tokens: {tokens})."
        )

    model_inputs = {
        key: value for key, value in encoded.items() if key != "offset_mapping"
    }
    return {
        "sentence": clean_sentence,
        "model_inputs": model_inputs,
        "tokens": tokens,
        "occurrences": occurrences,
    }


def extract_target_embeddings(
    sentence: str,
    target_word: str,
    tokenizer: Any,
    model: Any,
    occurrence: int | None = None,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Extract a target word's (13, 768) hidden states across layers 0..12.

    When a target word splits into multiple WordPiece subwords (e.g., 'token' +
    '##ization'), their vectors are averaged at each layer.
    """
    located = find_target_token_occurrences(
        sentence=sentence,
        target_word=target_word,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
    )
    occurrences = located["occurrences"]
    tokens = located["tokens"]

    if len(occurrences) > 1 and occurrence is None:
        raise ValueError(
            f"Target word {target_word.strip()!r} appears {len(occurrences)} times in "
            f"{located['sentence']!r} at token positions {occurrences} "
            f"(occurrence indices 0..{len(occurrences) - 1}). "
            f"Specify an occurrence index to choose one."
        )

    chosen_occ_idx = 0 if occurrence is None else occurrence
    if not 0 <= chosen_occ_idx < len(occurrences):
        raise ValueError(
            f"Occurrence index {chosen_occ_idx} is out of range for target word "
            f"{target_word.strip()!r} in {located['sentence']!r}; "
            f"found {len(occurrences)} occurrence(s) at token positions {occurrences}."
        )

    chosen_positions = occurrences[chosen_occ_idx]
    matched_tokens = [tokens[idx] for idx in chosen_positions]

    with torch.no_grad():
        outputs = model(**located["model_inputs"], output_hidden_states=True)

    # outputs.hidden_states: tuple of 13 tensors (layer 0 embeddings + 12 encoder layers),
    # each shaped (1, seq_len, 768).
    stacked_layers = torch.stack(outputs.hidden_states, dim=0).squeeze(1)  # (13, seq_len, 768)
    selected_vectors = stacked_layers[:, chosen_positions, :]  # (13, k, 768)
    averaged_vector = selected_vectors.mean(dim=1)  # (13, 768)

    return {
        "sentence": located["sentence"],
        "tokens": tokens,
        "token_positions": chosen_positions,
        "matched_tokens": matched_tokens,
        "averaged_subwords": len(chosen_positions) > 1,
        "occurrence_index": chosen_occ_idx,
        "total_occurrences": len(occurrences),
        "all_occurrence_positions": occurrences,
        "vectors": averaged_vector,
    }


def compute_pairwise_cosine_similarity(vectors: torch.Tensor) -> torch.Tensor:
    """Compute a symmetric (N, N) cosine similarity matrix with exact 1.0 diagonal."""
    normed = F.normalize(vectors, p=2, dim=-1)
    sim = torch.matmul(normed, normed.T)
    sim = 0.5 * (sim + sim.T)
    sim = torch.clamp(sim, -1.0, 1.0)
    sim.fill_diagonal_(1.0)
    return sim


def compute_pca_2d(vectors: torch.Tensor) -> dict[str, Any] | None:
    """Project (N, D) vectors onto their top 2 principal components using torch.linalg.svd.

    Returns None when fewer than 3 vectors are provided, since 2D PCA on < 3
    points is degenerate/misleading.
    """
    num_points = vectors.size(0)
    if num_points < 3:
        return None

    centered = vectors - vectors.mean(dim=0, keepdim=True)
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:2].clone()  # (2, D)

    # Stabilize sign of each principal component for deterministic plotting.
    for comp_idx in range(components.size(0)):
        max_col = int(torch.argmax(components[comp_idx].abs()).item())
        if components[comp_idx, max_col] < 0:
            components[comp_idx] *= -1

    coords = torch.matmul(centered, components.T)  # (N, 2)

    variances = (singular_values ** 2) / max(1, num_points - 1)
    total_var = variances.sum()
    if total_var > 0:
        explained_ratio = (variances[:2] / total_var).tolist()
    else:
        explained_ratio = [0.0, 0.0]

    return {
        "points": [
            {
                "index": idx,
                "x": round(float(coords[idx, 0].item()), DECIMALS),
                "y": round(float(coords[idx, 1].item()), DECIMALS),
            }
            for idx in range(num_points)
        ],
        "explained_variance_ratio": [round(float(v), DECIMALS) for v in explained_ratio],
    }


def analyze_contextual_embeddings(
    sentences: list[str],
    target_word: str,
    layer: int,
    tokenizer: Any,
    model: Any,
    occurrence: int | None = None,
    occurrences: list[int | None] | None = None,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Compare a target word's contextual embeddings across 2-8 sentences and layers 0-12."""
    if not MIN_SENTENCES <= len(sentences) <= MAX_SENTENCES:
        raise ValueError(
            f"Provide between {MIN_SENTENCES} and {MAX_SENTENCES} sentences "
            f"(got {len(sentences)})."
        )
    if not 0 <= layer < NUM_HIDDEN_LAYERS:
        raise ValueError(f"layer must be between 0 and {NUM_HIDDEN_LAYERS - 1}.")
    if occurrences is not None and len(occurrences) != len(sentences):
        raise ValueError(
            f"occurrences length ({len(occurrences)}) must match sentences length ({len(sentences)})."
        )

    extracted_items: list[dict[str, Any]] = []
    for idx, sentence in enumerate(sentences):
        occ_for_sentence = occurrences[idx] if occurrences is not None else occurrence
        item = extract_target_embeddings(
            sentence=sentence,
            target_word=target_word,
            tokenizer=tokenizer,
            model=model,
            occurrence=occ_for_sentence,
            max_tokens=max_tokens,
        )
        extracted_items.append(item)

    # Shape: (num_sentences, 13, 768)
    all_vectors = torch.stack([item["vectors"] for item in extracted_items], dim=0)

    similarity_by_layer: list[list[list[float]]] = []
    for layer_idx in range(NUM_HIDDEN_LAYERS):
        sim_matrix = compute_pairwise_cosine_similarity(all_vectors[:, layer_idx, :])
        similarity_by_layer.append(_round_nested(sim_matrix.tolist()))

    pair_curves: list[dict[str, Any]] = []
    num_sentences = len(sentences)
    for i in range(num_sentences):
        for j in range(i + 1, num_sentences):
            pair_curves.append(
                {
                    "i": i,
                    "j": j,
                    "label": f"S{i + 1} vs S{j + 1}",
                    "similarities": [
                        similarity_by_layer[layer_idx][i][j]
                        for layer_idx in range(NUM_HIDDEN_LAYERS)
                    ],
                }
            )

    selected_layer_vectors = all_vectors[:, layer, :]
    pca = compute_pca_2d(selected_layer_vectors)
    pca_message = (
        None
        if pca is not None
        else (
            f"2D PCA requires at least 3 sentences (got {num_sentences}). "
            "Add at least one more sentence to compute a meaningful 2D projection."
        )
    )

    sentence_matches = [
        {
            "index": idx,
            "sentence": item["sentence"],
            "tokens": item["tokens"],
            "token_positions": item["token_positions"],
            "matched_tokens": item["matched_tokens"],
            "averaged_subwords": item["averaged_subwords"],
            "occurrence_index": item["occurrence_index"],
            "total_occurrences": item["total_occurrences"],
        }
        for idx, item in enumerate(extracted_items)
    ]

    any_subword_averaged = any(m["averaged_subwords"] for m in sentence_matches)
    subword_note = (
        "One or more target words split into multiple WordPiece subword tokens; "
        "their hidden-state vectors were averaged at each layer."
        if any_subword_averaged
        else None
    )

    return {
        "target_word": target_word.strip(),
        "layer": layer,
        "num_layers": NUM_HIDDEN_LAYERS,
        "sentences": sentence_matches,
        "similarity_matrix": similarity_by_layer[layer],
        "similarity_by_layer": similarity_by_layer,
        "pair_curves": pair_curves,
        "pca": pca,
        "pca_message": pca_message,
        "subword_note": subword_note,
    }
