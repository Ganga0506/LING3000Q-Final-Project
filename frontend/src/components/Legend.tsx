import { VIRIDIS_GRADIENT_CSS } from "../utils/attention";

export function Legend() {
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
