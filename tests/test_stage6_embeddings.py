"""Stage 6 tests: contextual embeddings, cosine similarity, subwords, and 2D PCA."""

import pytest
import torch
from fastapi.testclient import TestClient

from backend.embeddings import SPECIAL_TOKENS, find_target_token_occurrences
from backend.main import app


@pytest.fixture(scope="module")
def client():
    """Run FastAPI lifespan once per module so BERT loads once."""
    with TestClient(app) as test_client:
        yield test_client


def test_same_word_same_context_has_unit_similarity(client: TestClient):
    resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "She deposited cash at the local bank.",
                "She deposited cash at the local bank.",
            ],
            "target_word": "bank",
            "layer": 12,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    sim = data["similarity_matrix"]
    assert abs(sim[0][1] - 1.0) < 1e-4
    assert abs(sim[1][0] - 1.0) < 1e-4
    assert sim[0][0] == 1.0
    assert sim[1][1] == 1.0
    # Fewer than 3 sentences -> PCA omitted with a clear explanation.
    assert data["pca"] is None
    assert "3" in data["pca_message"]


def test_bank_money_pairs_more_similar_than_money_vs_river_at_later_layers(
    client: TestClient,
):
    resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "She deposited money at the bank.",
                "He withdrew cash from the bank.",
                "We sat on the grassy river bank.",
            ],
            "target_word": "bank",
            "layer": 12,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    sim = torch.tensor(data["similarity_matrix"])

    # Symmetric with diagonal 1.0 across every layer 0..12
    for layer_sim_list in data["similarity_by_layer"]:
        layer_sim = torch.tensor(layer_sim_list)
        assert torch.allclose(layer_sim, layer_sim.T, atol=1e-6)
        assert torch.allclose(torch.diag(layer_sim), torch.ones(3), atol=1e-6)

    money_money = sim[0, 1].item()
    money_river_a = sim[0, 2].item()
    money_river_b = sim[1, 2].item()
    assert money_money > money_river_a
    assert money_money > money_river_b

    # 3 sentences -> 2D PCA projection must be populated
    assert data["pca"] is not None
    assert data["pca_message"] is None
    assert len(data["pca"]["points"]) == 3
    assert len(data["pca"]["explained_variance_ratio"]) == 2
    assert len(data["pair_curves"]) == 3
    assert all(len(curve["similarities"]) == 13 for curve in data["pair_curves"])


def test_missing_and_ambiguous_word_errors_and_occurrence_disambiguation(
    client: TestClient,
):
    # Missing word
    missing_resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "The dog chased the cat.",
                "The cat slept quietly.",
            ],
            "target_word": "bank",
            "layer": 12,
        },
    )
    assert missing_resp.status_code == 422
    assert "not found" in missing_resp.json()["detail"].lower()

    # Ambiguous word (appears twice) without occurrence index
    ambiguous_resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "The bank near the river bank flooded.",
                "She walked past the bank.",
            ],
            "target_word": "bank",
            "layer": 12,
        },
    )
    assert ambiguous_resp.status_code == 422
    detail = ambiguous_resp.json()["detail"]
    assert "2 times" in detail
    assert "occurrence" in detail.lower()

    # Disambiguate using per-sentence occurrences
    disambig_resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "The bank near the river bank flooded.",
                "The bank near the river bank flooded.",
            ],
            "target_word": "bank",
            "layer": 12,
            "occurrences": [0, 1],
        },
    )
    assert disambig_resp.status_code == 200
    disambig_data = disambig_resp.json()
    pos_0 = disambig_data["sentences"][0]["token_positions"]
    pos_1 = disambig_data["sentences"][1]["token_positions"]
    assert pos_0 != pos_1


def test_cls_and_sep_are_never_selected_as_target(client: TestClient):
    for special in ("[CLS]", "[SEP]", "cls", "sep"):
        resp = client.post(
            "/api/embeddings",
            json={
                "sentences": [
                    "The dog chased the cat.",
                    "The cat chased the dog.",
                ],
                "target_word": special,
                "layer": 12,
            },
        )
        assert resp.status_code == 422

    tokenizer = app.state.tokenizer
    located = find_target_token_occurrences(
        "The dog chased the cat.",
        "the",
        tokenizer,
    )
    tokens = located["tokens"]
    for occ in located["occurrences"]:
        for idx in occ:
            assert tokens[idx] not in SPECIAL_TOKENS
            assert 0 < idx < len(tokens) - 1


def test_subword_target_word_averages_multiple_subwords(client: TestClient):
    resp = client.post(
        "/api/embeddings",
        json={
            "sentences": [
                "WordPiece tokenization splits rare words.",
                "Careful tokenization improves model quality.",
            ],
            "target_word": "tokenization",
            "layer": 12,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["subword_note"] is not None
    for item in data["sentences"]:
        assert item["averaged_subwords"] is True
        assert len(item["matched_tokens"]) >= 2
        assert any(tok.startswith("##") for tok in item["matched_tokens"])
