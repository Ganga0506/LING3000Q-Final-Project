import { useState, type CSSProperties } from "react";
import type { TokenDetail } from "../api";
import { attentionToColor, diffToColor } from "../utils/attention";

interface HeatmapProps {
  matrix: number[][];
  tokens: TokenDetail[];
  selectedRow: number | null;
  onSelectRow: (rowIndex: number | null) => void;
  mode?: "attention" | "difference";
  maxAbsDiff?: number;
  maxCellSize?: number;
}

interface HoveredCell {
  row: number;
  col: number;
  weight: number;
  x: number;
  y: number;
}

function getTokenLabelClass(token: TokenDetail): string {
  if (token.is_special) return "token-special";
  if (token.is_subword) return "token-subword";
  return "token-word";
}

function formatSigned(value: number): string {
  if (Math.abs(value) < 1e-12) return "0.0000";
  return `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

export function Heatmap({
  matrix,
  tokens,
  selectedRow,
  onSelectRow,
  mode = "attention",
  maxAbsDiff = 0.5,
  maxCellSize = 40,
}: HeatmapProps) {
  const [hovered, setHovered] = useState<HoveredCell | null>(null);

  if (tokens.length === 0 || matrix.length === 0) {
    return (
      <div className="empty-state">
        No tokens to display with the current filter.
      </div>
    );
  }

  // Size cells sensibly for typical 12-30 token sentences while keeping long ones scrollable.
  const cellSize = Math.max(
    20,
    Math.min(maxCellSize, Math.floor(620 / tokens.length)),
  );
  const gridStyle = {
    "--cell-size": `${cellSize}px`,
  } as CSSProperties;

  const selectedToken =
    selectedRow !== null && selectedRow < tokens.length
      ? tokens[selectedRow]
      : null;

  const topTargets =
    selectedRow !== null && matrix[selectedRow]
      ? matrix[selectedRow]
          .map((weight, colIdx) => ({
            token: tokens[colIdx],
            weight,
          }))
          .sort((a, b) =>
            mode === "difference"
              ? Math.abs(b.weight) - Math.abs(a.weight)
              : b.weight - a.weight,
          )
          .slice(0, 5)
      : [];

  return (
    <div className="heatmap-wrapper">
      <div className="heatmap-scroll" style={gridStyle}>
        <div
          className="heatmap-grid"
          role="grid"
          aria-label={
            mode === "difference"
              ? "Attention difference matrix"
              : "Attention weights matrix"
          }
        >
          <div className="corner-label" aria-hidden="true">
            Query \ Key
          </div>

          <div className="col-headers">
            {tokens.map((token, colIdx) => (
              <div
                key={`col-${token.index}-${colIdx}`}
                className={`col-header ${getTokenLabelClass(token)} ${
                  hovered?.col === colIdx ? "is-hovered" : ""
                }`}
                title={`${token.token} (pos ${colIdx})`}
              >
                <span>{token.display_token}</span>
              </div>
            ))}
          </div>

          {matrix.map((rowValues, rowIdx) => {
            const queryToken = tokens[rowIdx];
            const isSelected = selectedRow === rowIdx;
            const isDimmed = selectedRow !== null && !isSelected;

            return (
              <div
                key={`row-${queryToken.index}-${rowIdx}`}
                className={`heatmap-row ${isSelected ? "row-selected" : ""} ${
                  isDimmed ? "row-dimmed" : ""
                }`}
                role="row"
              >
                <button
                  type="button"
                  className={`row-header ${getTokenLabelClass(queryToken)} ${
                    isSelected ? "is-selected" : ""
                  } ${hovered?.row === rowIdx ? "is-hovered" : ""}`}
                  onClick={() => onSelectRow(isSelected ? null : rowIdx)}
                  title={`Click to ${isSelected ? "clear" : "highlight"} row for "${queryToken.token}"`}
                >
                  {queryToken.display_token}
                </button>

                <div className="row-cells">
                  {rowValues.map((weight, colIdx) => {
                    const bgColor =
                      mode === "difference"
                        ? diffToColor(weight, maxAbsDiff)
                        : attentionToColor(weight);

                    return (
                      <div
                        key={`cell-${rowIdx}-${colIdx}`}
                        role="gridcell"
                        className={`heatmap-cell ${
                          hovered?.row === rowIdx && hovered?.col === colIdx
                            ? "cell-active"
                            : ""
                        }`}
                        style={{ backgroundColor: bgColor }}
                        onMouseEnter={(e) =>
                          setHovered({
                            row: rowIdx,
                            col: colIdx,
                            weight,
                            x: e.clientX,
                            y: e.clientY,
                          })
                        }
                        onMouseMove={(e) =>
                          setHovered({
                            row: rowIdx,
                            col: colIdx,
                            weight,
                            x: e.clientX,
                            y: e.clientY,
                          })
                        }
                        onMouseLeave={() => setHovered(null)}
                        onClick={() => onSelectRow(isSelected ? null : rowIdx)}
                      />
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {selectedToken && (
        <div className="row-summary" aria-live="polite">
          <div>
            <strong>Selected query token:</strong>{" "}
            <code>{selectedToken.token}</code> (
            {mode === "difference" ? "largest shifts B − A" : "top attended keys"}
            ):
          </div>
          <div className="top-targets">
            {topTargets.map((item, idx) => (
              <span key={`${item.token.index}-${idx}`} className="target-pill">
                <code>{item.token.token}</code>{" "}
                <span>
                  {mode === "difference"
                    ? formatSigned(item.weight)
                    : `${(item.weight * 100).toFixed(1)}%`}
                </span>
              </span>
            ))}
          </div>
        </div>
      )}

      {hovered && tokens[hovered.row] && tokens[hovered.col] && (
        <div
          className="heatmap-tooltip"
          style={{
            left: hovered.x + 14,
            top: hovered.y + 14,
          }}
          role="status"
        >
          <div>
            <strong>Query:</strong> <code>{tokens[hovered.row].token}</code>
            {tokens[hovered.row].is_subword && (
              <span className="tooltip-sub">
                {" "}
                (display: {tokens[hovered.row].display_token})
              </span>
            )}
          </div>
          <div>
            <strong>Key:</strong> <code>{tokens[hovered.col].token}</code>
            {tokens[hovered.col].is_subword && (
              <span className="tooltip-sub">
                {" "}
                (display: {tokens[hovered.col].display_token})
              </span>
            )}
          </div>
          <div>
            <strong>
              {mode === "difference" ? "Diff (B − A):" : "Weight:"}
            </strong>{" "}
            {mode === "difference"
              ? formatSigned(hovered.weight)
              : `${hovered.weight.toFixed(4)} (${(hovered.weight * 100).toFixed(2)}%)`}
          </div>
        </div>
      )}
    </div>
  );
}
