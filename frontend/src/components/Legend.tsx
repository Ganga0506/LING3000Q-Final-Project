import {
  DIVERGING_GRADIENT_CSS,
  VIRIDIS_GRADIENT_CSS,
} from "../utils/attention";

interface LegendProps {
  mode?: "attention" | "difference";
  maxAbsDiff?: number;
}

export function Legend({ mode = "attention", maxAbsDiff = 0.5 }: LegendProps) {
  if (mode === "difference") {
    const bound = Math.max(0.01, maxAbsDiff).toFixed(2);
    return (
      <div className="legend-bar" aria-label="Difference Heatmap Legend">
        <div className="legend-axis-note">
          <strong>Difference (B &minus; A):</strong> Rows (Query position)
          &rarr; Columns (Key position)
        </div>

        <div className="legend-scale">
          <span className="scale-label">-{bound} (A higher)</span>
          <div
            className="scale-gradient"
            style={{ background: DIVERGING_GRADIENT_CSS }}
            aria-hidden="true"
          />
          <span className="scale-label">0.00</span>
          <span className="scale-label">+{bound} (B higher)</span>
        </div>

        <div className="legend-tokens">
          <span className="legend-tip">
            Colorblind-safe blue &harr; white &harr; orange diverging scale
          </span>
        </div>
      </div>
    );
  }

  return (
    <div className="legend-bar" aria-label="Heatmap Legend">
      <div className="legend-axis-note">
        <strong>Axis guide:</strong> Rows (Query tokens) &rarr; attend to &rarr;
        Columns (Key tokens)
      </div>

      <div className="legend-scale">
        <span className="scale-label">0.00 (Low)</span>
        <div
          className="scale-gradient"
          style={{ background: VIRIDIS_GRADIENT_CSS }}
          aria-hidden="true"
        />
        <span className="scale-label">1.00 (High)</span>
      </div>

      <div className="legend-tokens">
        <span className="token-chip token-chip-special">[CLS] / [SEP]</span>
        <span className="token-chip token-chip-subword">##subword</span>
        <span className="legend-tip">Click any row token to highlight its row</span>
      </div>
    </div>
  );
}
