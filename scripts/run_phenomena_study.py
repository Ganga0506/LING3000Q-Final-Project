"""Stage 7: Run real BERT head-sweeps and embedding comparisons for all presets.

Saves raw measured results to docs/findings_raw.json and docs/findings_raw.md
without inventing conclusions beyond the observed numbers.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.attention import load_bert
from backend.embeddings import analyze_contextual_embeddings
from backend.presets import PRESETS
from backend.sweep import run_head_sweep

DOCS_DIR = PROJECT_ROOT / "docs"


def _find_first_token_index(tokens: list[str], target: str) -> int:
    lowered = target.lower()
    for idx, token in enumerate(tokens):
        if token in {"[CLS]", "[SEP]", "[PAD]"}:
            continue
        if token == lowered:
            return idx
    raise ValueError(f"Token {target!r} not found in {tokens}")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_bert()

    sweep_records: list[dict[str, Any]] = []
    embedding_records: list[dict[str, Any]] = []

    for preset in PRESETS:
        if preset.get("sweep_probes"):
            for probe in preset["sweep_probes"]:
                sentence = preset["sentences"][probe["sentence_index"]]
                encoded = tokenizer(sentence, return_tensors="pt")
                tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
                query_idx = _find_first_token_index(tokens, probe["query_token"])
                target_indices = [
                    _find_first_token_index(tokens, t) for t in probe["target_tokens"]
                ]

                result = run_head_sweep(
                    sentence=sentence,
                    query_index=query_idx,
                    target_indices=target_indices,
                    tokenizer=tokenizer,
                    model=model,
                    source="scratch",
                )

                t0 = result["per_target"][0]
                t1 = result["per_target"][1] if len(result["per_target"]) > 1 else None

                winner_by_mean = t0["token"]
                winner_by_peak = t0["token"]
                if t1 is not None:
                    if t1["mean"] > t0["mean"]:
                        winner_by_mean = t1["token"]
                    elif t1["mean"] == t0["mean"]:
                        winner_by_mean = "tie"

                    peak0 = t0["top_heads"][0]["attention"]
                    peak1 = t1["top_heads"][0]["attention"]
                    if peak1 > peak0:
                        winner_by_peak = t1["token"]
                    elif peak1 == peak0:
                        winner_by_peak = "tie"

                sweep_records.append(
                    {
                        "preset_id": preset["id"],
                        "category": preset["category"],
                        "probe_label": probe["label"],
                        "sentence": sentence,
                        "query_token": result["query_token"],
                        "query_index": query_idx,
                        "targets": result["per_target"],
                        "winner_by_mean": winner_by_mean,
                        "winner_by_peak": winner_by_peak,
                        "max_abs_diff": result["max_abs_diff"],
                    }
                )

        if preset["suggested_view"] == "embeddings" and preset.get("target_word"):
            emb = analyze_contextual_embeddings(
                sentences=preset["sentences"],
                target_word=preset["target_word"],
                layer=12,
                tokenizer=tokenizer,
                model=model,
            )
            embedding_records.append(
                {
                    "preset_id": preset["id"],
                    "category": preset["category"],
                    "target_word": preset["target_word"],
                    "sentences": [s["sentence"] for s in emb["sentences"]],
                    "pair_curves": [
                        {
                            "label": c["label"],
                            "layer_0": c["similarities"][0],
                            "layer_6": c["similarities"][6],
                            "layer_12": c["similarities"][12],
                            "all_layers": c["similarities"],
                        }
                        for c in emb["pair_curves"]
                    ],
                }
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "bert-base-uncased",
        "source": "scratch",
        "note": (
            "Raw measurements from bert-base-uncased after excluding [CLS]/[SEP] "
            "and renormalizing each query row to sum to 1.0."
        ),
        "sweeps": sweep_records,
        "embeddings": embedding_records,
    }

    json_path = DOCS_DIR / "findings_raw.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Raw Phenomena Study Measurements (`bert-base-uncased`)",
        "",
        f"- **Generated at:** {payload['generated_at']}",
        "- **Normalization:** `[CLS]` and `[SEP]` excluded per row; remaining key weights renormalized to sum to `1.0`.",
        "- **Baseline:** Mean and population standard deviation across all `144` (`12 × 12`) heads.",
        "",
        "## 1. Head Sweep Summary",
        "",
        "| Category | Preset | Probe | Target 1 (mean ± std, top head) | Target 2 (mean ± std, top head) | Winner (Mean / Peak) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for rec in sweep_records:
        t0 = rec["targets"][0]
        t0_top = t0["top_heads"][0]
        t0_str = (
            f"`{t0['token']}`: {t0['mean']:.4f} ± {t0['std']:.4f} "
            f"(L{t0_top['layer']}H{t0_top['head']}={t0_top['attention']:.4f})"
        )
        if len(rec["targets"]) > 1:
            t1 = rec["targets"][1]
            t1_top = t1["top_heads"][0]
            t1_str = (
                f"`{t1['token']}`: {t1['mean']:.4f} ± {t1['std']:.4f} "
                f"(L{t1_top['layer']}H{t1_top['head']}={t1_top['attention']:.4f})"
            )
        else:
            t1_str = "—"

        md_lines.append(
            f"| {rec['category']} | `{rec['preset_id']}` | {rec['probe_label']} | "
            f"{t0_str} | {t1_str} | `{rec['winner_by_mean']}` / `{rec['winner_by_peak']}` |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Top-5 Heads per Sweep Probe",
            "",
        ]
    )
    for rec in sweep_records:
        md_lines.append(f"### `{rec['preset_id']}` — {rec['probe_label']}")
        md_lines.append(f"Sentence: `{rec['sentence']}` (query: `{rec['query_token']}`)")
        for target in rec["targets"]:
            top5 = ", ".join(
                f"L{h['layer']}H{h['head']}={h['attention']:.4f}"
                for h in target["top_heads"][:5]
            )
            md_lines.append(
                f"- Target `{target['token']}` (mean={target['mean']:.4f}, std={target['std']:.4f}): {top5}"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## 3. Contextual Embedding Cosine Similarity (Layer 0 vs. Layer 6 vs. Layer 12)",
            "",
            "| Preset | Target Word | Pair | Layer 0 | Layer 6 | Layer 12 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for emb_rec in embedding_records:
        for pair in emb_rec["pair_curves"]:
            md_lines.append(
                f"| `{emb_rec['preset_id']}` | `{emb_rec['target_word']}` | {pair['label']} | "
                f"{pair['layer_0']:.4f} | {pair['layer_6']:.4f} | {pair['layer_12']:.4f} |"
            )

    md_path = DOCS_DIR / "findings_raw.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote {json_path} and {md_path}")
    print(f"Sweeps run: {len(sweep_records)}, Embedding sets run: {len(embedding_records)}")
    for rec in sweep_records:
        t0 = rec["targets"][0]
        t1 = rec["targets"][1]
        print(
            f"  [{rec['category']}] {rec['probe_label']}: "
            f"{t0['token']} mean={t0['mean']:.4f} (peak {t0['top_heads'][0]['attention']:.4f}) vs "
            f"{t1['token']} mean={t1['mean']:.4f} (peak {t1['top_heads'][0]['attention']:.4f}) "
            f"-> winner mean={rec['winner_by_mean']}, peak={rec['winner_by_peak']}"
        )


if __name__ == "__main__":
    main()
