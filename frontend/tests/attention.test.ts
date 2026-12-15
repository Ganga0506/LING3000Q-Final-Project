import assert from "node:assert/strict";
import test from "node:test";

import type { TokenDetail } from "../src/api.ts";
import {
  buildComparisonTokens,
  computeDifferenceMatrix,
  computeHeadMatrix,
  computeMaxAbsDiff,
  diffToColor,
  filterAndRenormalizeMatrix,
} from "../src/utils/attention.ts";

function makeTokens(labels: string[]): TokenDetail[] {
  return labels.map((label, index) => ({
    index,
    token: label,
    token_id: 100 + index,
    kind:
      label === "[CLS]"
        ? "cls"
        : label === "[SEP]"
          ? "sep"
          : label.startsWith("##")
            ? "subword"
            : "word",
    is_cls: label === "[CLS]",
    is_sep: label === "[SEP]",
    is_special: label === "[CLS]" || label === "[SEP]",
    is_subword: label.startsWith("##"),
    display_token: label.startsWith("##") ? label.slice(2) : label,
  }));
}

test("filterAndRenormalizeMatrix removes [CLS] and [SEP] and renormalizes rows to 1", () => {
  const tokens = makeTokens(["[CLS]", "the", "dog", "[SEP]"]);
  const matrix = [
    [0.5, 0.2, 0.2, 0.1],
    [0.4, 0.1, 0.3, 0.2],
    [0.2, 0.6, 0.2, 0.0],
    [0.1, 0.1, 0.1, 0.7],
  ];

  const filtered = filterAndRenormalizeMatrix(matrix, tokens, true);
  assert.deepEqual(
    filtered.tokens.map((t) => t.token),
    ["the", "dog"],
  );
  assert.equal(filtered.matrix.length, 2);

  // Row for "the": raw [0.1, 0.3] -> sum 0.4 -> [0.25, 0.75]
  assert.ok(Math.abs(filtered.matrix[0][0] - 0.25) < 1e-9);
  assert.ok(Math.abs(filtered.matrix[0][1] - 0.75) < 1e-9);
  // Row for "dog": raw [0.6, 0.2] -> sum 0.8 -> [0.75, 0.25]
  assert.ok(Math.abs(filtered.matrix[1][0] - 0.75) < 1e-9);
  assert.ok(Math.abs(filtered.matrix[1][1] - 0.25) < 1e-9);

  for (const row of filtered.matrix) {
    const sum = row.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9);
  }
});

test("computeDifferenceMatrix returns all zeros for identical matrices", () => {
  const matrix = [
    [0.2, 0.5, 0.3],
    [0.1, 0.7, 0.2],
    [0.4, 0.4, 0.2],
  ];
  const diff = computeDifferenceMatrix(matrix, matrix);
  assert.ok(diff !== null);
  assert.equal(computeMaxAbsDiff(diff), 0);
  for (const row of diff) {
    for (const value of row) {
      assert.equal(value, 0);
    }
  }
  assert.equal(diffToColor(0, 0), "rgb(247, 247, 247)");
});

test("computeDifferenceMatrix computes B - A and returns null on size mismatch", () => {
  const a = [
    [0.1, 0.9],
    [0.4, 0.6],
  ];
  const b = [
    [0.35, 0.65],
    [0.2, 0.8],
  ];
  const diff = computeDifferenceMatrix(a, b);
  assert.ok(diff !== null);
  assert.ok(Math.abs(diff[0][0] - 0.25) < 1e-9);
  assert.ok(Math.abs(diff[0][1] - -0.25) < 1e-9);
  assert.ok(Math.abs(diff[1][0] - -0.2) < 1e-9);
  assert.ok(Math.abs(diff[1][1] - 0.2) < 1e-9);
  assert.ok(Math.abs(computeMaxAbsDiff(diff) - 0.25) < 1e-9);

  const mismatched = [[1.0]];
  assert.equal(computeDifferenceMatrix(a, mismatched), null);
});

test("computeHeadMatrix averages heads cleanly and buildComparisonTokens marks differing positions", () => {
  const attentions = [
    [
      [
        [0.2, 0.8],
        [0.6, 0.4],
      ],
      [
        [0.4, 0.6],
        [0.2, 0.8],
      ],
    ],
  ];
  const mean = computeHeadMatrix(attentions, 0, "mean");
  assert.ok(Math.abs(mean[0][0] - 0.3) < 1e-9);
  assert.ok(Math.abs(mean[0][1] - 0.7) < 1e-9);

  const combined = buildComparisonTokens(
    makeTokens(["the", "excited"]),
    makeTokens(["the", "tired"]),
  );
  assert.equal(combined[0].display_token, "the");
  assert.equal(combined[1].display_token, "excited / tired");
});
