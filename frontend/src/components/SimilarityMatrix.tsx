import { useState } from "react";
import type { EmbeddingSentenceMatch } from "../api";
import { attentionToColor, VIRIDIS_GRADIENT_CSS } from "../utils/attention";

interface SimilarityMatrixProps {
  matrix: number[][];
  sentences: EmbeddingSentenceMatch[];
  layer: number;
}

interface HoveredSimCell {
  i: number;
  j: number;
  value: number;
  x: number;
  y: number;
}

export function SimilarityMatrix({
  matrix,
  sentences,
  layer,
}: SimilarityMatrixProps) {
  const [hovered, setHovered] = useState<HoveredSimCell | null>(null);

  return (
    <div className="sim-matrix-card">
      <div className="heatmap-panel-header">
        <h3>Cosine Similarity Matrix (Layer {layer})</h3>
        <div className="legend-scale">
          <span className="scale-label">0.00</span>
          <div
            className="scale-gradient"
            style={{ background: VIRIDIS_GRADIENT_CSS }}
            aria-hidden="true"
          />
          <span className="scale-label">1.00</span>
        </div>
      </div>

      <div className="sim-grid-scroll">
        <table className="sim-table" aria-label="Pairwise cosine similarity matrix">
          <thead>
            <tr>
              <th className="sim-corner">Pair</th>
              {sentences.map((s) => (
                <th key={s.index} title={s.sentence}>
                  S{s.index + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th scope="row" title={sentences[i]?.sentence}>
                  S{i + 1}
                </th>
                {row.map((val, j) => {
                  const textColor = val >= 0.55 ? "#0f172a" : "#ffffff";
                  return (
                    <td
                      key={j}
                      className="sim-cell"
                      style={{
                        backgroundColor: attentionToColor(val),
                        color: textColor,
                      }}
                      onMouseEnter={(e) =>
                        setHovered({ i, j, value: val, x: e.clientX, y: e.clientY })
                      }
                      onMouseMove={(e) =>
                        setHovered({ i, j, value: val, x: e.clientX, y: e.clientY })
                      }
                      onMouseLeave={() => setHovered(null)}
                    >
                      {val.toFixed(3)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hovered && sentences[hovered.i] && sentences[hovered.j] && (
        <div
          className="heatmap-tooltip"
          style={{ left: hovered.x + 14, top: hovered.y + 14 }}
          role="status"
        >
          <div>
            <strong>S{hovered.i + 1}:</strong> {sentences[hovered.i].sentence}
          </div>
          <div>
            <strong>S{hovered.j + 1}:</strong> {sentences[hovered.j].sentence}
          </div>
          <div>
            <strong>Cosine similarity:</strong> {hovered.value.toFixed(4)}
          </div>
        </div>
      )}
    </div>
  );
}
