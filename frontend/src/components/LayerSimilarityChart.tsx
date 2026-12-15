import { useMemo, useState } from "react";
import type { EmbeddingPairCurve, EmbeddingSentenceMatch } from "../api";

// Colorblind-safe Okabe-Ito palette
const SERIES_COLORS = [
  "#0072B2",
  "#E69F00",
  "#009E73",
  "#CC79A7",
  "#D55E00",
  "#56B4E9",
  "#332288",
  "#882255",
];

interface LayerSimilarityChartProps {
  pairCurves: EmbeddingPairCurve[];
  sentences: EmbeddingSentenceMatch[];
  selectedLayer: number;
}

interface HoveredPoint {
  label: string;
  layer: number;
  similarity: number;
  x: number;
  y: number;
}

export function LayerSimilarityChart({
  pairCurves,
  sentences,
  selectedLayer,
}: LayerSimilarityChartProps) {
  const defaultSelected = useMemo(
    () => pairCurves.slice(0, 6).map((c) => c.label),
    [pairCurves],
  );
  const [visibleLabels, setVisibleLabels] = useState<string[] | null>(null);
  const [hovered, setHovered] = useState<HoveredPoint | null>(null);

  const activeSet = useMemo(() => {
    if (visibleLabels === null) {
      return new Set(defaultSelected);
    }
    const valid = new Set(pairCurves.map((c) => c.label));
    const filtered = visibleLabels.filter((l) => valid.has(l));
    return new Set(filtered.length > 0 ? filtered : defaultSelected);
  }, [visibleLabels, defaultSelected, pairCurves]);

  const activeCurves = pairCurves.filter((c) => activeSet.has(c.label));

  function togglePair(label: string) {
    const next = new Set(activeSet);
    if (next.has(label)) {
      if (next.size > 1) {
        next.delete(label);
      }
    } else {
      next.add(label);
    }
    setVisibleLabels(Array.from(next));
  }

  let minVal = 1.0;
  for (const curve of activeCurves) {
    for (const v of curve.similarities) {
      if (v < minVal) minVal = v;
    }
  }
  const yMin = Math.max(0, Math.floor((minVal - 0.05) * 20) / 20);
  const yMax = 1.0;
  const ySpan = Math.max(0.05, yMax - yMin);

  const width = 580;
  const height = 270;
  const padLeft = 50;
  const padRight = 20;
  const padTop = 18;
  const padBottom = 38;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const toX = (layerIdx: number) => padLeft + (layerIdx / 12) * plotW;
  const toY = (sim: number) =>
    padTop + ((yMax - sim) / ySpan) * plotH;

  const yTicks = Array.from({ length: 5 }, (_, idx) => yMin + (ySpan * idx) / 4);

  return (
    <div className="chart-card">
      <div className="heatmap-panel-header">
        <h3>Similarity Across Layers (0&ndash;12)</h3>
        <span className="helper-note">Layer 0 = input embedding, 1&ndash;12 = encoder</span>
      </div>

      <div className="pair-toggles" role="group" aria-label="Select sentence pairs">
        {pairCurves.map((curve, idx) => {
          const color = SERIES_COLORS[idx % SERIES_COLORS.length];
          const checked = activeSet.has(curve.label);
          const sA = sentences[curve.i]?.sentence ?? "";
          const sB = sentences[curve.j]?.sentence ?? "";
          return (
            <label
              key={curve.label}
              className={`pair-chip ${checked ? "pair-chip-active" : ""}`}
              title={`${curve.label}: "${sA}" vs "${sB}"`}
            >
              <input
                type="checkbox"
                checked={checked}
                onChange={() => togglePair(curve.label)}
              />
              <span className="pair-dot" style={{ backgroundColor: color }} />
              <span>{curve.label}</span>
            </label>
          );
        })}
      </div>

      <div className="svg-chart-wrap">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="chart-svg"
          role="img"
          aria-label="Line chart of cosine similarity across layers 0 to 12"
        >
          {/* Horizontal gridlines and Y ticks */}
          {yTicks.map((tick, idx) => {
            const y = toY(tick);
            return (
              <g key={idx}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#e2e8f0"
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize="11"
                  fill="#475569"
                >
                  {tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Selected layer vertical indicator */}
          <line
            x1={toX(selectedLayer)}
            y1={padTop}
            x2={toX(selectedLayer)}
            y2={height - padBottom}
            stroke="#94a3b8"
            strokeDasharray="4 4"
            strokeWidth={1.5}
          />

          {/* X-axis ticks (0..12) */}
          {Array.from({ length: 13 }, (_, layerIdx) => {
            const x = toX(layerIdx);
            return (
              <text
                key={layerIdx}
                x={x}
                y={height - 14}
                textAnchor="middle"
                fontSize="11"
                fontWeight={layerIdx === selectedLayer ? "700" : "400"}
                fill={layerIdx === selectedLayer ? "#1d4ed8" : "#475569"}
              >
                {layerIdx}
              </text>
            );
          })}
          <text
            x={padLeft + plotW / 2}
            y={height - 1}
            textAnchor="middle"
            fontSize="11"
            fill="#64748b"
          >
            Layer
          </text>

          {/* Lines & points */}
          {pairCurves.map((curve, idx) => {
            if (!activeSet.has(curve.label)) return null;
            const color = SERIES_COLORS[idx % SERIES_COLORS.length];
            const pointsAttr = curve.similarities
              .map((sim, layerIdx) => `${toX(layerIdx)},${toY(sim)}`)
              .join(" ");

            return (
              <g key={curve.label}>
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth={2.2}
                  points={pointsAttr}
                />
                {curve.similarities.map((sim, layerIdx) => (
                  <circle
                    key={layerIdx}
                    cx={toX(layerIdx)}
                    cy={toY(sim)}
                    r={layerIdx === selectedLayer ? 5 : 3.5}
                    fill={color}
                    stroke="#ffffff"
                    strokeWidth={1.2}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={(e) =>
                      setHovered({
                        label: curve.label,
                        layer: layerIdx,
                        similarity: sim,
                        x: e.clientX,
                        y: e.clientY,
                      })
                    }
                    onMouseMove={(e) =>
                      setHovered({
                        label: curve.label,
                        layer: layerIdx,
                        similarity: sim,
                        x: e.clientX,
                        y: e.clientY,
                      })
                    }
                    onMouseLeave={() => setHovered(null)}
                  />
                ))}
              </g>
            );
          })}
        </svg>
      </div>

      {hovered && (
        <div
          className="heatmap-tooltip"
          style={{ left: hovered.x + 14, top: hovered.y + 14 }}
          role="status"
        >
          <div>
            <strong>{hovered.label}</strong> (Layer {hovered.layer})
          </div>
          <div>
            <strong>Cosine similarity:</strong> {hovered.similarity.toFixed(4)}
          </div>
        </div>
      )}
    </div>
  );
}
