import type { AttentionSource, HeadSelection } from "../api";

interface ControlsProps {
  layer: number;
  numLayers: number;
  onLayerChange: (layer: number) => void;
  head: HeadSelection;
  numHeads: number;
  onHeadChange: (head: HeadSelection) => void;
  source: AttentionSource;
  onSourceChange: (source: AttentionSource) => void;
  hideSpecialTokens: boolean;
  onHideSpecialTokensChange: (hide: boolean) => void;
  disabled: boolean;
}

export function Controls({
  layer,
  numLayers,
  onLayerChange,
  head,
  numHeads,
  onHeadChange,
  source,
  onSourceChange,
  hideSpecialTokens,
  onHideSpecialTokensChange,
  disabled,
}: ControlsProps) {
  return (
    <section className="panel controls-panel" aria-label="Attention Controls">
      <div className="controls-grid">
        <div className="control-group">
          <label className="field-label" htmlFor="layer-select">
            Layer (0-indexed: 0–{numLayers - 1})
          </label>
          <select
            id="layer-select"
            className="control-select"
            value={layer}
            onChange={(e) => onLayerChange(Number(e.target.value))}
            disabled={disabled}
          >
            {Array.from({ length: numLayers }, (_, idx) => (
              <option key={idx} value={idx}>
                Layer {idx}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label className="field-label" htmlFor="head-select">
            Attention Head (0-indexed: 0–{numHeads - 1})
          </label>
          <select
            id="head-select"
            className="control-select"
            value={head === "mean" ? "mean" : String(head)}
            onChange={(e) =>
              onHeadChange(
                e.target.value === "mean" ? "mean" : Number(e.target.value),
              )
            }
            disabled={disabled}
          >
            <option value="mean">Mean of all heads</option>
            {Array.from({ length: numHeads }, (_, idx) => (
              <option key={idx} value={String(idx)}>
                Head {idx}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <span className="field-label">Attention Source</span>
          <div className="source-toggle" role="group" aria-label="Attention Source">
            <button
              type="button"
              className={`toggle-btn ${source === "scratch" ? "active" : ""}`}
              onClick={() => onSourceChange("scratch")}
              disabled={disabled}
            >
              From-Scratch
            </button>
            <button
              type="button"
              className={`toggle-btn ${source === "huggingface" ? "active" : ""}`}
              onClick={() => onSourceChange("huggingface")}
              disabled={disabled}
            >
              Hugging Face
            </button>
          </div>
        </div>
      </div>

      <div className="special-toggle-row">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={hideSpecialTokens}
            onChange={(e) => onHideSpecialTokensChange(e.target.checked)}
            disabled={disabled}
          />
          <span>Hide [CLS]/[SEP]</span>
        </label>
        <p className="helper-note">
          Removes <code>[CLS]</code> and <code>[SEP]</code> rows/columns and
          renormalizes each remaining row to sum to 1.0. Because BERT often
          parks heavy default attention on <code>[CLS]</code> and{" "}
          <code>[SEP]</code>, hiding them makes word-to-word relationships much
          easier to see.
        </p>
      </div>
    </section>
  );
}
