"""Stage 3: FastAPI backend serving BERT and from-scratch attention matrices."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from backend.attention import MODEL_NAME, load_bert
from backend.embeddings import (
    MAX_SENTENCES,
    MIN_SENTENCES,
    NUM_HIDDEN_LAYERS,
    analyze_contextual_embeddings,
)
from backend.presets import CATEGORIES, PRESETS
from backend.scratch_attention import compute_attention_tensors
from backend.sweep import run_head_sweep

MAX_TOKENS = 64
NUM_LAYERS = 12
NUM_HEADS = 12
DECIMALS = 4

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
]


def _validate_non_empty_text(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Sentence must not be empty.")
    return cleaned


def _validate_layer_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"layer must be an integer between 0 and {NUM_LAYERS - 1}.")
    if not 0 <= value < NUM_LAYERS:
        raise ValueError(f"layer must be between 0 and {NUM_LAYERS - 1}.")
    return value


def _validate_head_value(value: Any) -> int | Literal["mean"]:
    if isinstance(value, bool):
        raise ValueError("head must be an integer 0-11 or 'mean'.")
    if isinstance(value, int):
        if not 0 <= value < NUM_HEADS:
            raise ValueError(f"head must be between 0 and {NUM_HEADS - 1}, or 'mean'.")
        return value
    if value == "mean":
        return "mean"
    raise ValueError(f"head must be an integer 0-{NUM_HEADS - 1} or 'mean'.")


class AttentionRequest(BaseModel):
    """Request body for extracting a single layer/head (or head-averaged) attention matrix."""

    sentence: str
    layer: int = Field(default=0, ge=0, le=NUM_LAYERS - 1)
    head: int | Literal["mean"] = Field(default=0)
    source: Literal["scratch", "huggingface"] = Field(default="scratch")

    @field_validator("sentence")
    @classmethod
    def check_sentence(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("layer", mode="before")
    @classmethod
    def check_layer(cls, value: Any) -> int:
        return _validate_layer_value(value)

    @field_validator("head", mode="before")
    @classmethod
    def check_head(cls, value: Any) -> int | Literal["mean"]:
        return _validate_head_value(value)


class EmbeddingsRequest(BaseModel):
    """Request body for comparing contextual embeddings of a target word."""

    sentences: list[str]
    target_word: str
    layer: int = Field(default=12, ge=0, le=NUM_HIDDEN_LAYERS - 1)
    occurrence: int | None = None
    occurrences: list[int | None] | None = None

    @field_validator("sentences")
    @classmethod
    def check_sentences_list(cls, values: list[str]) -> list[str]:
        if not MIN_SENTENCES <= len(values) <= MAX_SENTENCES:
            raise ValueError(
                f"Provide between {MIN_SENTENCES} and {MAX_SENTENCES} sentences."
            )
        return [_validate_non_empty_text(item) for item in values]

    @field_validator("target_word")
    @classmethod
    def check_target_word(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("layer", mode="before")
    @classmethod
    def check_hidden_layer(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"layer must be an integer between 0 and {NUM_HIDDEN_LAYERS - 1}."
            )
        if not 0 <= value < NUM_HIDDEN_LAYERS:
            raise ValueError(
                f"layer must be between 0 and {NUM_HIDDEN_LAYERS - 1}."
            )
        return value


class SweepRequest(BaseModel):
    """Request body for sweeping all 144 (layer, head) pairs for query -> targets."""

    sentence: str
    query_index: int
    target_indices: list[int]
    source: Literal["scratch", "huggingface"] = Field(default="scratch")

    @field_validator("sentence")
    @classmethod
    def check_sweep_sentence(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("query_index", mode="before")
    @classmethod
    def check_query_index(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("query_index must be an integer.")
        return value

    @field_validator("target_indices")
    @classmethod
    def check_target_indices(cls, values: list[int]) -> list[int]:
        if not 1 <= len(values) <= 2:
            raise ValueError("target_indices must contain 1 or 2 token indices.")
        return values


class AllAttentionRequest(BaseModel):
    """Request body for extracting the full (layers x heads x seq x seq) tensor."""

    sentence: str
    source: Literal["scratch", "huggingface"] = Field(default="scratch")

    @field_validator("sentence")
    @classmethod
    def check_sentence(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class CompareRequest(BaseModel):
    """Request body for comparing attention matrices of two sentences."""

    sentence_a: str
    sentence_b: str
    layer: int = Field(default=0, ge=0, le=NUM_LAYERS - 1)
    head: int | Literal["mean"] = Field(default=0)
    source: Literal["scratch", "huggingface"] = Field(default="scratch")

    @field_validator("sentence_a", "sentence_b")
    @classmethod
    def check_sentences(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("layer", mode="before")
    @classmethod
    def check_layer(cls, value: Any) -> int:
        return _validate_layer_value(value)

    @field_validator("head", mode="before")
    @classmethod
    def check_head(cls, value: Any) -> int | Literal["mean"]:
        return _validate_head_value(value)


class EmbeddingsRequest(BaseModel):
    """Request body for comparing contextual embeddings of a target word."""

    sentences: list[str]
    target_word: str
    layer: int = Field(default=12, ge=0, le=NUM_HIDDEN_LAYERS - 1)
    occurrence: int | None = None
    occurrences: list[int | None] | None = None

    @field_validator("sentences")
    @classmethod
    def check_sentences_list(cls, values: list[str]) -> list[str]:
        if not MIN_SENTENCES <= len(values) <= MAX_SENTENCES:
            raise ValueError(
                f"Provide between {MIN_SENTENCES} and {MAX_SENTENCES} sentences."
            )
        return [_validate_non_empty_text(item) for item in values]

    @field_validator("target_word")
    @classmethod
    def check_target_word(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("layer", mode="before")
    @classmethod
    def check_hidden_layer(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"layer must be an integer between 0 and {NUM_HIDDEN_LAYERS - 1}."
            )
        if not 0 <= value < NUM_HIDDEN_LAYERS:
            raise ValueError(
                f"layer must be between 0 and {NUM_HIDDEN_LAYERS - 1}."
            )
        return value


class SweepRequest(BaseModel):
    """Request body for sweeping all 144 (layer, head) pairs for query -> targets."""

    sentence: str
    query_index: int
    target_indices: list[int]
    source: Literal["scratch", "huggingface"] = Field(default="scratch")

    @field_validator("sentence")
    @classmethod
    def check_sweep_sentence(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("query_index", mode="before")
    @classmethod
    def check_query_index(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("query_index must be an integer.")
        return value

    @field_validator("target_indices")
    @classmethod
    def check_target_indices(cls, values: list[int]) -> list[int]:
        if not 1 <= len(values) <= 2:
            raise ValueError("target_indices must contain 1 or 2 token indices.")
        return values


def _round_nested(data: Any, decimals: int = DECIMALS) -> Any:
    """Recursively round nested lists of floats to keep JSON payloads compact."""
    if isinstance(data, list):
        return [_round_nested(item, decimals) for item in data]
    return round(float(data), decimals)


def _get_model_bundle(request: Request) -> tuple[Any, Any]:
    tokenizer = getattr(request.app.state, "tokenizer", None)
    model = getattr(request.app.state, "model", None)
    if tokenizer is None or model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return tokenizer, model


def _build_single_attention_response(
    tokenizer: Any,
    model: Any,
    sentence: str,
    layer: int,
    head: int | Literal["mean"],
    source: Literal["scratch", "huggingface"],
) -> tuple[dict[str, Any], torch.Tensor]:
    try:
        computed = compute_attention_tensors(
            sentence=sentence,
            tokenizer=tokenizer,
            model=model,
            source=source,
            layer=layer,
            max_tokens=MAX_TOKENS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    layer_weights = computed["weights"]  # (12, seq_len, seq_len)
    if head == "mean":
        matrix = layer_weights.mean(dim=0)
    else:
        matrix = layer_weights[head]

    details = computed["token_details"]
    payload = {
        "sentence": sentence,
        "layer": layer,
        "head": head,
        "source": source,
        "seq_len": len(details),
        "tokens": computed["tokens"],
        "token_kinds": [d["kind"] for d in details],
        "display_tokens": [d["display_token"] for d in details],
        "token_details": details,
        "attention": _round_nested(matrix.tolist()),
    }
    return payload, matrix


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load bert-base-uncased once on startup and release references on shutdown."""
    tokenizer, model = load_bert(MODEL_NAME)
    app.state.tokenizer = tokenizer
    app.state.model = model
    try:
        yield
    finally:
        app.state.tokenizer = None
        app.state.model = None


app = FastAPI(
    title="Transformer Attention Visualizer API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service health and loaded model metadata."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "max_tokens": MAX_TOKENS,
    }


@app.post("/api/attention")
def get_attention(body: AttentionRequest, request: Request) -> dict[str, Any]:
    """Return a single (seq_len x seq_len) attention matrix and token metadata."""
    tokenizer, model = _get_model_bundle(request)
    payload, _ = _build_single_attention_response(
        tokenizer=tokenizer,
        model=model,
        sentence=body.sentence,
        layer=body.layer,
        head=body.head,
        source=body.source,
    )
    return payload


@app.post("/api/attention/all")
def get_all_attention(body: AllAttentionRequest, request: Request) -> dict[str, Any]:
    """Return the full (layers x heads x seq_len x seq_len) attention tensor."""
    tokenizer, model = _get_model_bundle(request)
    try:
        computed = compute_attention_tensors(
            sentence=body.sentence,
            tokenizer=tokenizer,
            model=model,
            source=body.source,
            layer=None,
            max_tokens=MAX_TOKENS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    details = computed["token_details"]
    return {
        "sentence": body.sentence,
        "source": body.source,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "seq_len": len(details),
        "tokens": computed["tokens"],
        "token_kinds": [d["kind"] for d in details],
        "display_tokens": [d["display_token"] for d in details],
        "token_details": details,
        "attentions": _round_nested(computed["weights"].tolist()),
    }


@app.post("/api/compare")
def compare_attention(body: CompareRequest, request: Request) -> dict[str, Any]:
    """Return attention matrices for two sentences and their difference when lengths match."""
    tokenizer, model = _get_model_bundle(request)
    result_a, matrix_a = _build_single_attention_response(
        tokenizer=tokenizer,
        model=model,
        sentence=body.sentence_a,
        layer=body.layer,
        head=body.head,
        source=body.source,
    )
    result_b, matrix_b = _build_single_attention_response(
        tokenizer=tokenizer,
        model=model,
        sentence=body.sentence_b,
        layer=body.layer,
        head=body.head,
        source=body.source,
    )

    token_count_a = result_a["seq_len"]
    token_count_b = result_b["seq_len"]
    token_counts_differ = token_count_a != token_count_b
    difference = (
        None if token_counts_differ else _round_nested((matrix_a - matrix_b).tolist())
    )

    return {
        "layer": body.layer,
        "head": body.head,
        "source": body.source,
        "result_a": result_a,
        "result_b": result_b,
        "token_count_a": token_count_a,
        "token_count_b": token_count_b,
        "token_counts_differ": token_counts_differ,
        "difference": difference,
    }


@app.post("/api/embeddings")
def compare_embeddings(body: EmbeddingsRequest, request: Request) -> dict[str, Any]:
    """Compare a target word's contextual embeddings across sentences and layers 0-12."""
    tokenizer, model = _get_model_bundle(request)
    try:
        return analyze_contextual_embeddings(
            sentences=body.sentences,
            target_word=body.target_word,
            layer=body.layer,
            tokenizer=tokenizer,
            model=model,
            occurrence=body.occurrence,
            occurrences=body.occurrences,
            max_tokens=MAX_TOKENS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/presets")
def list_presets() -> dict[str, Any]:
    """Return curated linguistic presets grouped by phenomenon category."""
    return {
        "categories": CATEGORIES,
        "presets": PRESETS,
    }


@app.post("/api/sweep")
def sweep_attention(body: SweepRequest, request: Request) -> dict[str, Any]:
    """Sweep all 12x12=144 attention heads for query_index attending to target_indices."""
    tokenizer, model = _get_model_bundle(request)
    try:
        return run_head_sweep(
            sentence=body.sentence,
            query_index=body.query_index,
            target_indices=body.target_indices,
            tokenizer=tokenizer,
            model=model,
            source=body.source,
            max_tokens=MAX_TOKENS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
