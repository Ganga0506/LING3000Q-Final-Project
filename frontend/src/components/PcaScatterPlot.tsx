import { useState } from "react";
import type { EmbeddingSentenceMatch, PcaProjection } from "../api";

const POINT_COLORS = [
  "#0072B2",
  "#E69F00",
  "#009E73",
  "#CC79A7",
  "#D55E00",
  "#56B4E9",
  "#332288",
  "#882255",
];

interface PcaScatterPlotProps {
  pca: PcaProjection | null;
  pcaMessage: string | null;
  sentences: EmbeddingSentenceMatch[];
  layer: number;
}

interface HoveredPcaPoint {
  index: number;
  xCoord: number;
  yCoord: number;
  clientX: number;
  clientY: number;
}

export function PcaScatterPlot({
  pca,
  pcaMessage,
  sentences,
  layer,
}: PcaScatterPlotProps) {
  const [hovered, setHovered] = useState<HoveredPcaPoint | null>(null);

  if (!pca) {
    return (
      <div className="chart-card">
        <div className="heatmap-panel-header">
          <h3>2D PCA Projection (Layer {layer})</h3>
        </div>
        <div className="notice-banner" role="status">
          {pcaMessage ?? "Add at least 3 sentences to view a 2D PCA plot."}
        </div>
      </div>
    );
  }

  const width = 520;
  const height = 300;
  const pad = 48;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  const xs = pca.points.map((p) => p.x);
  const ys = pca.points.map((p) => p.y);
  const maxAbsX = Math.max(0.5, ...xs.map((v) => Math.abs(v))) * 1.18;
  const maxAbsY = Math.max(0.5, ...ys.map((v) => Math.abs(v))) * 1.18;

  const toPxX = (x: number) => pad + ((x + maxAbsX) / (2 * maxAbsX)) * plotW;
  const toPxY = (y: number) => pad + ((maxAbsY - y) / (2 * maxAbsY)) * plotH;

  const ev1 = (pca.explained_variance_ratio[0] * 100).toFixed(1);
  const ev2 = (pca.explained_variance_ratio[1] * 100).toFixed(1);

  return (
    <div className="chart-card">
      <div className="heatmap-panel-header">
        <h3>2D PCA Projection (Layer {layer})</h3>
        <span className="helper-note">
          Variance explained: PC1 {ev1}%, PC2 {ev2}%
        </span>
      </div>

      <div className="svg-chart-wrap">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="chart-svg"
          role="img"
          aria-label="2D PCA scatter plot of target word embeddings"
        >
          {/* Plot border */}
          <rect
            x={pad}
            y={pad}
            width={plotW}
            height={plotH}
            fill="#f8fafc"
            stroke="#cbd5e1"
          />

          {/* Zero crosshairs */}
          <line
            x1={toPxX(0)}
            y1={pad}
            x2={toPxX(0)}
            y2={height - pad}
            stroke="#cbd5e1"
            strokeDasharray="4 4"
          />
          <line
            x1={pad}
            y1={toPxY(0)}
            x2={width - pad}
            y2={toPxY(0)}
            stroke="#cbd5e1"
            strokeDasharray="4 4"
          />

          {/* Axis labels */}
          <text
            x={width / 2}
            y={height - 12}
            textAnchor="middle"
            fontSize="11"
            fill="#475569"
          >
            PC1 ({ev1}%)
          </text>
          <text
            x={16}
            y={height / 2}
            textAnchor="middle"
            fontSize="11"
            fill="#475569"
            transform={`rotate(-90 16 ${height / 2})`}
          >
            PC2 ({ev2}%)
          </text>

          {/* Points */}
          {pca.points.map((pt) => {
            const cx = toPxX(pt.x);
            const cy = toPxY(pt.y);
            const color = POINT_COLORS[pt.index % POINT_COLORS.length];

            return (
              <g
                key={pt.index}
                style={{ cursor: "pointer" }}
                onMouseEnter={(e) =>
                  setHovered({
                    index: pt.index,
                    xCoord: pt.x,
                    yCoord: pt.y,
                    clientX: e.clientX,
                    clientY: e.clientY,
                  })
                }
                onMouseMove={(e) =>
                  setHovered({
                    index: pt.index,
                    xCoord: pt.x,
                    yCoord: pt.y,
                    clientX: e.clientX,
                    clientY: e.clientY,
                  })
                }
                onMouseLeave={() => setHovered(null)}
              >
                <circle
                  cx={cx}
                  cy={cy}
                  r={8}
                  fill={color}
                  stroke="#ffffff"
                  strokeWidth={2}
                />
                <text
                  x={cx + 11}
                  y={cy + 4}
                  fontSize="12"
                  fontWeight="700"
                  fill="#0f172a"
                >
                  S{pt.index + 1}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <ul className="pca-sentence-list">
        {sentences.map((s) => (
          <li key={s.index}>
            <span
              className="pair-dot"
              style={{
                backgroundColor: POINT_COLORS[s.index % POINT_COLORS.length],
              }}
            />
            <strong>S{s.index + 1}:</strong> {s.sentence}{" "}
            <span className="helper-note">
              (token{s.matched_tokens.length > 1 ? "s" : ""}:{" "}
              <code>{s.matched_tokens.join(" + ")}</code>)
            </span>
          </li>
        ))}
      </ul>

      {hovered && sentences[hovered.index] && (
        <div
          className="heatmap-tooltip"
          style={{ left: hovered.clientX + 14, top: hovered.clientY + 14 }}
          role="status"
        >
          <div>
            <strong>S{hovered.index + 1}:</strong>{" "}
            {sentences[hovered.index].sentence}
          </div>
          <div>
            <strong>PC1:</strong> {hovered.xCoord.toFixed(3)},{" "}
            <strong>PC2:</strong> {hovered.yCoord.toFixed(3)}
          </div>
        </div>
      )}
    </div>
  );
}
