import { useState } from "react";
import {
  fetchHeadSweep,
  type AttentionSource,
  type HeadSelection,
  type SweepResponse,
  type SweepTargetStats,
  type TokenDetail,
} from "../api";
import {
  attentionToColor,
  DIVERGING_GRADIENT_CSS,
  diffToColor,
  VIRIDIS_GRADIENT_CSS,
} from "../utils/attention";

interface HeadSweepPanelProps {
  sentence: string;
  tokenDetails: TokenDetail[];
  source: AttentionSource;
  activeLayer: number;
  activeHead: HeadSelection;
  onSelectLayerHead: (layer: number, head: number) => void;
}

interface HoveredSweepCell {
  title: string;
  layer: number;
  head: number;
  value: number;
  isDiff: boolean;
  x: number;
  y: number;
}

function SweepGrid({
  title,
  grid,
  isDiff,
  maxScale,
  activeLayer,
  activeHead,
  onSelectLayerHead,
  onHover,
}: {
  title: string;
  grid: number[][];
  isDiff: boolean;
  maxScale: number;
  activeLayer: number;
  activeHead: HeadSelection;
  onSelectLayerHead: (layer: number, head: number) => void;
  onHover: (cell: HoveredSweepCell | null) => void;
}) {
  return (
    <div className="sweep-grid-card">
      <div className="sweep-grid-header">
        <h4>{title}</h4>
        <div className="legend-scale">
          <span className="scale-label">
            {isDiff ? `-${maxScale.toFixed(2)}` : "0.00"}
          </span>
          <div
            className="scale-gradient"
            style={{
              background: isDiff ? DIVERGING_GRADIENT_CSS : VIRIDIS_GRADIENT_CSS,
            }}
            aria-hidden="true"
          />
          <span className="scale-label">
            {isDiff ? `+${maxScale.toFixed(2)}` : maxScale.toFixed(2)}
          </span>
        </div>
      </div>

      <div className="sweep-table-scroll">
        <table className="sweep-table" aria-label={title}>
          <thead>
            <tr>
              <th>L\H</th>
              {Array.from({ length: 12 }, (_, h) => (
                <th key={h}>H{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {grid.map((row, lIdx) => (
              <tr key={lIdx}>
                <th scope="row">L{lIdx}</th>
                {row.map((val, hIdx) => {
                  const isActive =
                    activeLayer === lIdx && activeHead === hIdx;
                  const bg = isDiff
                    ? diffToColor(val, maxScale)
                    : attentionToColor(maxScale > 0 ? val / maxScale : 0);

                  return (
                    <td key={hIdx}>
                      <button
                        type="button"
                        className={`sweep-cell-btn ${isActive ? "sweep-cell-active" : ""}`}
                        style={{ backgroundColor: bg }}
                        onClick={() => onSelectLayerHead(lIdx, hIdx)}
                        onMouseEnter={(e) =>
                          onHover({
                            title,
                            layer: lIdx,
                            head: hIdx,
                            value: val,
                            isDiff,
                            x: e.clientX,
                            y: e.clientY,
                          })
                        }
                        onMouseMove={(e) =>
                          onHover({
                            title,
                            layer: lIdx,
                            head: hIdx,
                            value: val,
                            isDiff,
                            x: e.clientX,
                            y: e.clientY,
                          })
                        }
                        onMouseLeave={() => onHover(null)}
                        aria-label={`Layer ${lIdx} Head ${hIdx}: ${val.toFixed(4)}`}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TargetStatsBlock({
  stats,
  onSelectLayerHead,
}: {
  stats: SweepTargetStats;
  onSelectLayerHead: (layer: number, head: number) => void;
}) {
  return (
    <div className="sweep-stats-box">
      <div className="sweep-stats-line">
        <strong>Target &ldquo;{stats.token}&rdquo;:</strong> 144-head baseline
        mean = <code>{stats.mean.toFixed(4)}</code>, std ={" "}
        <code>{stats.std.toFixed(4)}</code>
      </div>
      <div className="sweep-top-heads">
        <span className="helper-note">Top heads (click to inspect):</span>
        {stats.top_heads.slice(0, 6).map((item) => (
          <button
            key={`${stats.target_index}-${item.layer}-${item.head}`}
            type="button"
            className="example-btn"
            onClick={() => onSelectLayerHead(item.layer, item.head)}
          >
            L{item.layer} H{item.head} ({item.attention.toFixed(3)})
          </button>
        ))}
      </div>
    </div>
  );
}

export function HeadSweepPanel({
  sentence,
  tokenDetails,
  source,
  activeLayer,
  activeHead,
  onSelectLayerHead,
}: HeadSweepPanelProps) {
  const contentTokens = tokenDetails.filter((d) => !d.is_cls && !d.is_sep);

  const defaultQuery =
    contentTokens.find((t) => t.token === "it")?.index ??
    contentTokens[contentTokens.length - 1]?.index ??
    1;
  const defaultTarget1 =
    contentTokens.find((t) => t.token === "dog" && t.index !== defaultQuery)
      ?.index ??
    contentTokens.find((t) => t.index !== defaultQuery)?.index ??
    defaultQuery;
  const defaultTarget2 =
    contentTokens.find(
      (t) =>
        t.token === "cat" &&
        t.index !== defaultQuery &&
        t.index !== defaultTarget1,
    )?.index ?? null;

  const [queryIndex, setQueryIndex] = useState<number>(defaultQuery);
  const [target1Index, setTarget1Index] = useState<number>(defaultTarget1);
  const [target2Index, setTarget2Index] = useState<number | null>(
    defaultTarget2,
  );

  const [sweepData, setSweepData] = useState<SweepResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hovered, setHovered] = useState<HoveredSweepCell | null>(null);

  if (contentTokens.length < 2) {
    return null;
  }

  async function handleRunSweep() {
    const targets =
      target2Index !== null && target2Index !== target1Index
        ? [target1Index, target2Index]
        : [target1Index];

    setLoading(true);
    setError(null);
    try {
      const result = await fetchHeadSweep(
        sentence,
        queryIndex,
        targets,
        source,
      );
      setSweepData(result);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to run head sweep.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel sweep-panel" aria-label="Head Sweep">
      <div className="heatmap-panel-header">
        <div>
          <h2>Head Sweep (All 12 &times; 12 = 144 Heads)</h2>
          <p className="helper-note">
            Excludes <code>[CLS]</code>/<code>[SEP]</code> and renormalizes each
            query row to 1.0. Click any cell in a grid to jump the main heatmap
            above to that layer and head.
          </p>
        </div>
      </div>

      <div className="sweep-controls-grid">
        <div>
          <label className="field-label" htmlFor="sweep-query-select">
            Query token
          </label>
          <select
            id="sweep-query-select"
            className="control-select"
            value={queryIndex}
            onChange={(e) => setQueryIndex(Number(e.target.value))}
            disabled={loading}
          >
            {contentTokens.map((tok) => (
              <option key={tok.index} value={tok.index}>
                [{tok.index}] {tok.token}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="field-label" htmlFor="sweep-target1-select">
            Target token 1
          </label>
          <select
            id="sweep-target1-select"
            className="control-select"
            value={target1Index}
            onChange={(e) => {
              const next = Number(e.target.value);
              setTarget1Index(next);
              if (target2Index === next) {
                setTarget2Index(null);
              }
            }}
            disabled={loading}
          >
            {contentTokens.map((tok) => (
              <option key={tok.index} value={tok.index}>
                [{tok.index}] {tok.token}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="field-label" htmlFor="sweep-target2-select">
            Target token 2 (optional comparison)
          </label>
          <select
            id="sweep-target2-select"
            className="control-select"
            value={target2Index === null ? "" : String(target2Index)}
            onChange={(e) =>
              setTarget2Index(
                e.target.value === "" ? null : Number(e.target.value),
              )
            }
            disabled={loading}
          >
            <option value="">None (single target)</option>
            {contentTokens
              .filter((tok) => tok.index !== target1Index)
              .map((tok) => (
                <option key={tok.index} value={String(tok.index)}>
                  [{tok.index}] {tok.token}
                </option>
              ))}
          </select>
        </div>

        <div className="sweep-run-wrap">
          <button
            type="button"
            className="analyze-button"
            onClick={() => void handleRunSweep()}
            disabled={loading}
          >
            {loading ? "Sweeping 144 heads..." : "Run Head Sweep"}
          </button>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <strong>Error:</strong> {error}
        </div>
      )}

      {sweepData && (
        <div className="sweep-results">
          {sweepData.per_target.map((stats) => (
            <TargetStatsBlock
              key={stats.target_index}
              stats={stats}
              onSelectLayerHead={onSelectLayerHead}
            />
          ))}

          <div className="sweep-grids-container">
            {sweepData.per_target.map((stats) => {
              const flat = stats.grid.flat();
              const maxVal = Math.max(0.1, ...flat);
              return (
                <SweepGrid
                  key={stats.target_index}
                  title={`"${sweepData.query_token}" → "${stats.token}"`}
                  grid={stats.grid}
                  isDiff={false}
                  maxScale={maxVal}
                  activeLayer={activeLayer}
                  activeHead={activeHead}
                  onSelectLayerHead={onSelectLayerHead}
                  onHover={setHovered}
                />
              );
            })}

            {sweepData.difference_grid &&
              sweepData.per_target.length === 2 && (
                <SweepGrid
                  title={`Difference ("${sweepData.per_target[0].token}" − "${sweepData.per_target[1].token}")`}
                  grid={sweepData.difference_grid}
                  isDiff={true}
                  maxScale={Math.max(0.05, sweepData.max_abs_diff ?? 0.05)}
                  activeLayer={activeLayer}
                  activeHead={activeHead}
                  onSelectLayerHead={onSelectLayerHead}
                  onHover={setHovered}
                />
              )}
          </div>
        </div>
      )}

      {hovered && (
        <div
          className="heatmap-tooltip"
          style={{ left: hovered.x + 14, top: hovered.y + 14 }}
          role="status"
        >
          <div>
            <strong>{hovered.title}</strong>
          </div>
          <div>
            <strong>Layer {hovered.layer}, Head {hovered.head}</strong>
          </div>
          <div>
            <strong>{hovered.isDiff ? "Diff:" : "Attention:"}</strong>{" "}
            {hovered.isDiff && hovered.value > 0 ? "+" : ""}
            {hovered.value.toFixed(4)}
          </div>
        </div>
      )}
    </section>
  );
}
