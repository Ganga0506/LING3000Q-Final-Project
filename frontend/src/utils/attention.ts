import type { HeadSelection, TokenDetail } from "../api";

// Viridis-inspired 8-stop sequential palette (colorblind-safe & perceptually uniform).
const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],     // #440154 (0.00)
  [70, 50, 126],   // #46327e (0.14)
  [54, 92, 141],   // #365c8d (0.29)
  [39, 127, 142],  // #277f8e (0.43)
  [31, 161, 135],  // #1fa187 (0.57)
  [74, 193, 109],  // #4ac16d (0.71)
  [160, 218, 57],  // #a0da39 (0.86)
  [253, 231, 37],  // #fde725 (1.00)
];

// Colorblind-safe Blue - White - Orange diverging palette centered at 0.
const DIVERGING_STOPS: [number, number, number][] = [
  [33, 102, 172],  // #2166ac (negative: A > B)
  [103, 169, 207], // #67a9cf
  [247, 247, 247], // #f7f7f7 (0: no change)
  [241, 163, 64],  // #f1a340
  [179, 88, 6],    // #b35806 (positive: B > A)
];

function interpolatePalette(
  stops: [number, number, number][],
  t: number,
): string {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const lowIndex = Math.floor(scaled);
  const highIndex = Math.min(stops.length - 1, lowIndex + 1);
  const frac = scaled - lowIndex;

  const [r1, g1, b1] = stops[lowIndex];
  const [r2, g2, b2] = stops[highIndex];

  const r = Math.round(r1 + (r2 - r1) * frac);
  const g = Math.round(g1 + (g2 - g1) * frac);
  const b = Math.round(b1 + (b2 - b1) * frac);
  return `rgb(${r}, ${g}, ${b})`;
}

export function attentionToColor(weight: number): string {
  return interpolatePalette(VIRIDIS_STOPS, weight);
}

export function diffToColor(diff: number, maxAbs = 0.5): string {
  if (maxAbs <= 0) {
    return "rgb(247, 247, 247)";
  }
  const normalized = (diff / maxAbs + 1) / 2;
  return interpolatePalette(DIVERGING_STOPS, normalized);
}

export const VIRIDIS_GRADIENT_CSS = `linear-gradient(to right, ${VIRIDIS_STOPS.map(
  ([r, g, b]) => `rgb(${r}, ${g}, ${b})`,
).join(", ")})`;

export const DIVERGING_GRADIENT_CSS = `linear-gradient(to right, ${DIVERGING_STOPS.map(
  ([r, g, b]) => `rgb(${r}, ${g}, ${b})`,
).join(", ")})`;

export function computeHeadMatrix(
  attentions: number[][][][],
  layer: number,
  head: HeadSelection,
): number[][] {
  const layerHeads = attentions[layer];
  if (!layerHeads || layerHeads.length === 0) {
    return [];
  }

  if (head !== "mean") {
    return layerHeads[head] ?? [];
  }

  const numHeads = layerHeads.length;
  const seqLen = layerHeads[0].length;
  const meanMatrix: number[][] = Array.from({ length: seqLen }, () =>
    Array<number>(seqLen).fill(0),
  );

  for (let h = 0; h < numHeads; h++) {
    for (let r = 0; r < seqLen; r++) {
      for (let c = 0; c < seqLen; c++) {
        meanMatrix[r][c] += layerHeads[h][r][c];
      }
    }
  }

  for (let r = 0; r < seqLen; r++) {
    for (let c = 0; c < seqLen; c++) {
      meanMatrix[r][c] /= numHeads;
    }
  }

  return meanMatrix;
}

export interface FilteredAttentionView {
  matrix: number[][];
  tokens: TokenDetail[];
}

export function filterAndRenormalizeMatrix(
  matrix: number[][],
  tokenDetails: TokenDetail[],
  hideSpecialTokens: boolean,
): FilteredAttentionView {
  if (!hideSpecialTokens) {
    return { matrix, tokens: tokenDetails };
  }

  const keptIndices: number[] = [];
  const keptTokens: TokenDetail[] = [];

  tokenDetails.forEach((detail, idx) => {
    if (!detail.is_cls && !detail.is_sep) {
      keptIndices.push(idx);
      keptTokens.push(detail);
    }
  });

  const filteredMatrix = keptIndices.map((rowIdx) => {
    const rawRow = keptIndices.map((colIdx) => matrix[rowIdx]?.[colIdx] ?? 0);
    const rowSum = rawRow.reduce((acc, value) => acc + value, 0);
    if (rowSum <= 0) {
      return rawRow.map(() => 0);
    }
    return rawRow.map((value) => value / rowSum);
  });

  return {
    matrix: filteredMatrix,
    tokens: keptTokens,
  };
}

export function computeDifferenceMatrix(
  matrixA: number[][],
  matrixB: number[][],
): number[][] | null {
  if (matrixA.length !== matrixB.length) {
    return null;
  }

  const diffMatrix: number[][] = [];
  for (let r = 0; r < matrixA.length; r++) {
    const rowA = matrixA[r];
    const rowB = matrixB[r];
    if (!rowA || !rowB || rowA.length !== rowB.length) {
      return null;
    }
    diffMatrix.push(
      rowB.map((valB, c) => {
        const diff = valB - rowA[c];
        return Math.abs(diff) < 1e-12 ? 0 : diff;
      }),
    );
  }
  return diffMatrix;
}

export function computeMaxAbsDiff(diffMatrix: number[][]): number {
  let maxAbs = 0;
  for (const row of diffMatrix) {
    for (const val of row) {
      const abs = Math.abs(val);
      if (abs > maxAbs) {
        maxAbs = abs;
      }
    }
  }
  return maxAbs;
}

export function buildComparisonTokens(
  tokensA: TokenDetail[],
  tokensB: TokenDetail[],
): TokenDetail[] {
  const count = Math.min(tokensA.length, tokensB.length);
  const combined: TokenDetail[] = [];

  for (let i = 0; i < count; i++) {
    const a = tokensA[i];
    const b = tokensB[i];
    const same = a.token === b.token;
    combined.push({
      ...a,
      token: same ? a.token : `${a.token} → ${b.token}`,
      display_token: same
        ? a.display_token
        : `${a.display_token} / ${b.display_token}`,
      is_special: a.is_special && b.is_special,
      is_subword: a.is_subword || b.is_subword,
    });
  }

  return combined;
}
