"""Stage 3 tests: FastAPI endpoints, validation, CORS, and scratch vs HF parity."""

import pytest
import torch
from fastapi.testclient import TestClient

from backend.attention import DEFAULT_SENTENCE
from backend.main import app


@pytest.fixture(scope="module")
def client():
    """Run FastAPI lifespan once per module so BERT loads once at startup."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model"] == "bert-base-uncased"
    assert data["num_layers"] == 12
    assert data["num_heads"] == 12
    assert data["max_tokens"] == 64


def test_cors_allows_vite_and_react_origins(client: TestClient):
    for origin in ("http://localhost:5173", "http://localhost:3000"):
        resp = client.options(
            "/api/attention",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin


def test_attention_normal_request_and_subword_display(client: TestClient):
    resp = client.post(
        "/api/attention",
        json={
            "sentence": "Unbelievable tokenization!",
            "layer": 5,
            "head": 3,
            "source": "scratch",
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["layer"] == 5
    assert data["head"] == 3
    assert data["source"] == "scratch"

    tokens = data["tokens"]
    kinds = data["token_kinds"]
    display = data["display_tokens"]
    matrix = data["attention"]

    assert tokens[0] == "[CLS]"
    assert kinds[0] == "cls"
    assert tokens[-1] == "[SEP]"
    assert kinds[-1] == "sep"
    assert "subword" in kinds

    subword_idx = kinds.index("subword")
    assert tokens[subword_idx].startswith("##")
    assert display[subword_idx] == tokens[subword_idx][2:]

    seq_len = len(tokens)
    assert data["seq_len"] == seq_len
    assert len(matrix) == seq_len
    assert all(len(row) == seq_len for row in matrix)

    # Values are rounded to at most 4 decimal places.
    for row in matrix:
        for val in row:
            assert round(val, 4) == val


def test_attention_validation_errors(client: TestClient):
    # Out-of-range layers
    for bad_layer in (-1, 12):
        resp = client.post(
            "/api/attention",
            json={"sentence": DEFAULT_SENTENCE, "layer": bad_layer, "head": 0, "source": "scratch"},
        )
        assert resp.status_code == 422

    # Out-of-range / invalid heads (including boolean True)
    for bad_head in (-1, 12, "average", True):
        resp = client.post(
            "/api/attention",
            json={"sentence": DEFAULT_SENTENCE, "layer": 0, "head": bad_head, "source": "scratch"},
        )
        assert resp.status_code == 422

    # Empty or whitespace-only sentence
    for empty in ("", "   \n\t  "):
        resp = client.post(
            "/api/attention",
            json={"sentence": empty, "layer": 0, "head": 0, "source": "scratch"},
        )
        assert resp.status_code == 422

    # Overly long sentence (> 64 WordPiece tokens)
    long_sentence = " ".join(["dog"] * 70)
    resp = client.post(
        "/api/attention",
        json={"sentence": long_sentence, "layer": 0, "head": 0, "source": "scratch"},
    )
    assert resp.status_code == 422
    assert "64" in resp.json()["detail"]


def test_attention_mean_head_matches_average_of_heads(client: TestClient):
    mean_resp = client.post(
        "/api/attention",
        json={"sentence": DEFAULT_SENTENCE, "layer": 4, "head": "mean", "source": "scratch"},
    )
    assert mean_resp.status_code == 200
    mean_matrix = torch.tensor(mean_resp.json()["attention"])

    all_resp = client.post(
        "/api/attention/all",
        json={"sentence": DEFAULT_SENTENCE, "source": "scratch"},
    )
    assert all_resp.status_code == 200
    all_data = all_resp.json()
    all_tensor = torch.tensor(all_data["attentions"])
    assert all_tensor.shape == (12, 12, len(all_data["tokens"]), len(all_data["tokens"]))

    expected_mean = all_tensor[4].mean(dim=0)
    assert torch.allclose(mean_matrix, expected_mean, atol=2e-4)


def test_scratch_and_huggingface_sources_match(client: TestClient):
    scratch_resp = client.post(
        "/api/attention",
        json={"sentence": DEFAULT_SENTENCE, "layer": 5, "head": 3, "source": "scratch"},
    )
    hf_resp = client.post(
        "/api/attention",
        json={"sentence": DEFAULT_SENTENCE, "layer": 5, "head": 3, "source": "huggingface"},
    )
    assert scratch_resp.status_code == 200
    assert hf_resp.status_code == 200

    scratch_mat = torch.tensor(scratch_resp.json()["attention"])
    hf_mat = torch.tensor(hf_resp.json()["attention"])
    assert torch.allclose(scratch_mat, hf_mat, atol=1e-4)


def test_compare_endpoint_matching_and_mismatched_lengths(client: TestClient):
    # Matching token counts
    same_len_resp = client.post(
        "/api/compare",
        json={
            "sentence_a": "The dog chased the cat.",
            "sentence_b": "The cat chased the dog.",
            "layer": 5,
            "head": 3,
        },
    )
    assert same_len_resp.status_code == 200
    same_data = same_len_resp.json()
    assert same_data["token_counts_differ"] is False
    assert same_data["token_count_a"] == same_data["token_count_b"]
    assert same_data["difference"] is not None

    mat_a = torch.tensor(same_data["result_a"]["attention"])
    mat_b = torch.tensor(same_data["result_b"]["attention"])
    diff = torch.tensor(same_data["difference"])
    assert torch.allclose(diff, mat_a - mat_b, atol=2e-4)

    # Differing token counts -> flag set, no subtraction attempted
    diff_len_resp = client.post(
        "/api/compare",
        json={
            "sentence_a": "The dog barked.",
            "sentence_b": "The dog chased the cat because it was excited.",
            "layer": 5,
            "head": 3,
        },
    )
    assert diff_len_resp.status_code == 200
    diff_data = diff_len_resp.json()
    assert diff_data["token_counts_differ"] is True
    assert diff_data["token_count_a"] != diff_data["token_count_b"]
    assert diff_data["difference"] is None
