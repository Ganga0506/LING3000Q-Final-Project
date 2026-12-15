"""Stage 7 tests: linguistic presets endpoint and 144-head sweep endpoint."""

import math

import pytest
from fastapi.testclient import TestClient

from backend.attention import DEFAULT_SENTENCE
from backend.main import app


@pytest.fixture(scope="module")
def client():
    """Run FastAPI lifespan once per module so BERT loads once."""
    with TestClient(app) as test_client:
        yield test_client


def test_presets_endpoint_has_all_categories_and_valid_entries(client: TestClient):
    resp = client.get("/api/presets")
    assert resp.status_code == 200
    data = resp.json()

    categories = {c["id"] for c in data["categories"]}
    expected_categories = {
        "coreference",
        "negation",
        "polysemy",
        "syntax",
        "long_distance",
        "contextual_meaning",
    }
    assert categories == expected_categories

    by_category: dict[str, list[dict]] = {cat: [] for cat in expected_categories}
    for preset in data["presets"]:
        assert preset["id"]
        assert preset["category"] in expected_categories
        assert len(preset["sentences"]) >= 1
        assert preset["what_to_look_for"].strip()
        assert preset["suggested_view"] in {"single", "compare", "embeddings"}
        by_category[preset["category"]].append(preset)

    for cat, items in by_category.items():
        assert 3 <= len(items) <= 4, f"Category {cat} has {len(items)} presets"


def test_sweep_returns_144_entries_renormalized_and_sorted_top_heads(
    client: TestClient,
):
    # "The dog chased the cat because it was excited."
    # [0:[CLS], 1:the, 2:dog, 3:chased, 4:the, 5:cat, 6:because, 7:it, 8:was, 9:excited, 10:., 11:[SEP]]
    resp = client.post(
        "/api/sweep",
        json={
            "sentence": DEFAULT_SENTENCE,
            "query_index": 7,
            "target_indices": [2, 5],
            "source": "scratch",
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["query_token"] == "it"
    assert len(data["entries"]) == 144

    # Every (layer, head) row must sum to ~1.0 after [CLS]/[SEP] exclusion & renormalization.
    seen_pairs = set()
    for entry in data["entries"]:
        seen_pairs.add((entry["layer"], entry["head"]))
        assert math.isclose(entry["renormalized_row_sum"], 1.0, abs_tol=1e-4)
        assert len(entry["target_attentions"]) == 2
    assert len(seen_pairs) == 144

    # Check per_target stats, sorted top-10 heads, and 144-head baseline mean/std.
    assert len(data["per_target"]) == 2
    for target_pos, stats in enumerate(data["per_target"]):
        top_heads = stats["top_heads"]
        assert len(top_heads) == 10
        scores = [h["attention"] for h in top_heads]
        assert scores == sorted(scores, reverse=True)

        all_vals = [e["target_attentions"][target_pos] for e in data["entries"]]
        manual_mean = sum(all_vals) / 144
        manual_var = sum((v - manual_mean) ** 2 for v in all_vals) / 144
        assert math.isclose(stats["mean"], manual_mean, abs_tol=1e-3)
        assert math.isclose(stats["std"], math.sqrt(manual_var), abs_tol=1e-3)

    # Difference grid is 12x12 and equals target_1 - target_2.
    diff_grid = data["difference_grid"]
    grid_0 = data["per_target"][0]["grid"]
    grid_1 = data["per_target"][1]["grid"]
    assert len(diff_grid) == 12
    assert all(len(row) == 12 for row in diff_grid)
    for l_idx in range(12):
        for h_idx in range(12):
            assert math.isclose(
                diff_grid[l_idx][h_idx],
                grid_0[l_idx][h_idx] - grid_1[l_idx][h_idx],
                abs_tol=2e-4,
            )


def test_sweep_rejects_cls_and_sep_and_invalid_indices(client: TestClient):
    # [CLS] at index 0, [SEP] at index 11
    for bad_query in (0, 11, -1, 99):
        resp = client.post(
            "/api/sweep",
            json={
                "sentence": DEFAULT_SENTENCE,
                "query_index": bad_query,
                "target_indices": [2],
            },
        )
        assert resp.status_code == 422

    for bad_target in (0, 11, 99):
        resp = client.post(
            "/api/sweep",
            json={
                "sentence": DEFAULT_SENTENCE,
                "query_index": 7,
                "target_indices": [bad_target],
            },
        )
        assert resp.status_code == 422
