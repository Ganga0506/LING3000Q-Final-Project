import type { TokenDetail } from "../api";

interface RowFocusChartProps {
  tokensA: TokenDetail[];
  matrixA: number[][];
  tokensB: TokenDetail[];
  matrixB: number[][];
  focusedRow: number;
  onSelectRow: (rowIndex: number) => void;
}

export function RowFocusChart({
  tokensA,
  matrixA,
  tokensB,
  matrixB,
  focusedRow,
  onSelectRow,
}: RowFocusChartProps) {
  const maxRows = Math.max(tokensA.length, tokensB.length);
  if (maxRows === 0) {
    return null;
  }

  const safeRow = Math.max(0, Math.min(focusedRow, maxRows - 1));
  const sameLength = tokensA.length === tokensB.length;
  const rowA = matrixA[safeRow] ?? null;
  const rowB = matrixB[safeRow] ?? null;

  return (
    <section className="panel row-focus-panel" aria-label="Row Focus Comparison">
      <div className="row-focus-header">
        <div>
          <h3>Row Focus: Per-Token Attention Profile</h3>
          <p className="helper-note">
            Pick a query token position (or click any row in the heatmaps above)
            to compare how much attention that token gives to every key token in
            Sentence A vs. Sentence B.
          </p>
        </div>

        <div className="row-focus-picker">
          <label className="field-label" htmlFor="row-focus-select">
            Query position
          </label>
          <select
            id="row-focus-select"
            className="control-select"
            value={safeRow}
            onChange={(e) => onSelectRow(Number(e.target.value))}
          >
            {Array.from({ length: maxRows }, (_, idx) => {
              const tokA = tokensA[idx]?.display_token;
              const tokB = tokensB[idx]?.display_token;
              const label =
                tokA && tokB
                  ? tokA === tokB
                    ? `[${idx}] ${tokA}`
                    : `[${idx}] ${tokA} / ${tokB}`
                  : `[${idx}] ${tokA ?? tokB}`;
              return (
                <option key={idx} value={idx}>
                  {label}
                </option>
              );
            })}
          </select>
        </div>
      </div>

      <div className="bar-legend">
        <span className="bar-legend-item">
          <span className="swatch swatch-a" /> Sentence A
          {tokensA[safeRow] ? ` (query: "${tokensA[safeRow].token}")` : " (out of range)"}
        </span>
        <span className="bar-legend-item">
          <span className="swatch swatch-b" /> Sentence B
          {tokensB[safeRow] ? ` (query: "${tokensB[safeRow].token}")` : " (out of range)"}
        </span>
      </div>

      {sameLength && rowA && rowB ? (
        <div className="paired-bars">
          {tokensA.map((tokA, colIdx) => {
            const tokB = tokensB[colIdx];
            const weightA = rowA[colIdx] ?? 0;
            const weightB = rowB[colIdx] ?? 0;
            const label =
              tokA.display_token === tokB.display_token
                ? tokA.display_token
                : `${tokA.display_token} / ${tokB.display_token}`;

            return (
              <div key={colIdx} className="bar-row">
                <div className="bar-token-label" title={`pos ${colIdx}: ${tokA.token} vs ${tokB.token}`}>
                  {label}
                </div>
                <div className="bar-tracks">
                  <div className="bar-track-line">
                    <div
                      className="bar-fill bar-fill-a"
                      style={{ width: `${Math.min(100, weightA * 100)}%` }}
                    />
                    <span className="bar-value">{(weightA * 100).toFixed(1)}%</span>
                  </div>
                  <div className="bar-track-line">
                    <div
                      className="bar-fill bar-fill-b"
                      style={{ width: `${Math.min(100, weightB * 100)}%` }}
                    />
                    <span className="bar-value">{(weightB * 100).toFixed(1)}%</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="split-bars-grid">
          <div className="split-bars-col">
            <h4>Sentence A</h4>
            {rowA ? (
              tokensA.map((tok, colIdx) => {
                const w = rowA[colIdx] ?? 0;
                return (
                  <div key={colIdx} className="bar-row">
                    <div className="bar-token-label">{tok.display_token}</div>
                    <div className="bar-track-line">
                      <div
                        className="bar-fill bar-fill-a"
                        style={{ width: `${Math.min(100, w * 100)}%` }}
                      />
                      <span className="bar-value">{(w * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })
            ) : (
              <p className="helper-note">
                Position {safeRow} exceeds Sentence A&apos;s {tokensA.length} tokens.
              </p>
            )}
          </div>

          <div className="split-bars-col">
            <h4>Sentence B</h4>
            {rowB ? (
              tokensB.map((tok, colIdx) => {
                const w = rowB[colIdx] ?? 0;
                return (
                  <div key={colIdx} className="bar-row">
                    <div className="bar-token-label">{tok.display_token}</div>
                    <div className="bar-track-line">
                      <div
                        className="bar-fill bar-fill-b"
                        style={{ width: `${Math.min(100, w * 100)}%` }}
                      />
                      <span className="bar-value">{(w * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })
            ) : (
              <p className="helper-note">
                Position {safeRow} exceeds Sentence B&apos;s {tokensB.length} tokens.
              </p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
