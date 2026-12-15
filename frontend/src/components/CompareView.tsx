import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  fetchAllAttention,
  type AttentionAllResponse,
  type AttentionSource,
  type HeadSelection,
} from "../api";
import {
  buildComparisonTokens,
  computeDifferenceMatrix,
  computeHeadMatrix,
  computeMaxAbsDiff,
  filterAndRenormalizeMatrix,
} from "../utils/attention";
import { Controls } from "./Controls";
import { Heatmap } from "./Heatmap";
import { Legend } from "./Legend";
import { RowFocusChart } from "./RowFocusChart";

interface ExamplePair {
  label: string;
  sentenceA: string;
  sentenceB: string;
}

const EXAMPLE_PAIRS: ExamplePair[] = [
  {
    label: "Pronoun: excited vs. tired",
    sentenceA: "The dog chased the cat because it was excited.",
    sentenceB: "The dog chased the cat because it was tired.",
  },
  {
    label: "Negation: good vs. not good",
    sentenceA: "The movie was good.",
    sentenceB: "The movie was not good.",
  },
  {
    label: "Word order: cat/dog swap",
    sentenceA: "The cat chased the dog.",
    sentenceB: "The dog chased the cat.",
  },
];

interface CompareViewProps {
  layer: number;
  onLayerChange: (layer: number) => void;
  head: HeadSelection;
  onHeadChange: (head: HeadSelection) => void;
  source: AttentionSource;
  onSourceChange: (source: AttentionSource) => void;
  hideSpecialTokens: boolean;
  onHideSpecialTokensChange: (hide: boolean) => void;
  initialSentenceA?: string;
  initialSentenceB?: string;
  autoAnalyze?: boolean;
}

export function CompareView({
  layer,
  onLayerChange,
  head,
  onHeadChange,
  source,
  onSourceChange,
  hideSpecialTokens,
  onHideSpecialTokensChange,
  initialSentenceA,
  initialSentenceB,
  autoAnalyze = false,
}: CompareViewProps) {
  const startA = initialSentenceA ?? EXAMPLE_PAIRS[0].sentenceA;
  const startB = initialSentenceB ?? EXAMPLE_PAIRS[0].sentenceB;

  const [sentenceA, setSentenceA] = useState(startA);
  const [sentenceB, setSentenceB] = useState(startB);
  const [dataA, setDataA] = useState<AttentionAllResponse | null>(null);
  const [dataB, setDataB] = useState<AttentionAllResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [focusedRow, setFocusedRow] = useState<number | null>(null);
  const initialSourceRef = useRef(source);

  useEffect(() => {
    if (!autoAnalyze) return;
    let cancelled = false;
    Promise.all([
      fetchAllAttention(startA, initialSourceRef.current),
      fetchAllAttention(startB, initialSourceRef.current),
    ])
      .then(([resA, resB]) => {
        if (cancelled) return;
        setDataA(resA);
        setDataB(resB);
        setFocusedRow(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load comparison attention data.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [autoAnalyze, startA, startB]);

  const analyzePair = useCallback(
    async (textA: string, textB: string, targetSource: AttentionSource) => {
      const cleanA = textA.trim();
      const cleanB = textB.trim();
      if (!cleanA || !cleanB) {
        setError("Both Sentence A and Sentence B must be non-empty.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const [resA, resB] = await Promise.all([
          fetchAllAttention(cleanA, targetSource),
          fetchAllAttention(cleanB, targetSource),
        ]);
        setDataA(resA);
        setDataB(resB);
        setFocusedRow(null);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load comparison attention data.",
        );
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void analyzePair(sentenceA, sentenceB, source);
  }

  function handleExampleClick(pair: ExamplePair) {
    setSentenceA(pair.sentenceA);
    setSentenceB(pair.sentenceB);
    void analyzePair(pair.sentenceA, pair.sentenceB, source);
  }

  function handleSourceSwitch(nextSource: AttentionSource) {
    if (nextSource === source) return;
    onSourceChange(nextSource);
    if (sentenceA.trim() && sentenceB.trim()) {
      void analyzePair(sentenceA, sentenceB, nextSource);
    }
  }

  const viewA = useMemo(() => {
    if (!dataA) return { matrix: [], tokens: [] };
    const headMatrix = computeHeadMatrix(dataA.attentions, layer, head);
    return filterAndRenormalizeMatrix(
      headMatrix,
      dataA.token_details,
      hideSpecialTokens,
    );
  }, [dataA, layer, head, hideSpecialTokens]);

  const viewB = useMemo(() => {
    if (!dataB) return { matrix: [], tokens: [] };
    const headMatrix = computeHeadMatrix(dataB.attentions, layer, head);
    return filterAndRenormalizeMatrix(
      headMatrix,
      dataB.token_details,
      hideSpecialTokens,
    );
  }, [dataB, layer, head, hideSpecialTokens]);

  const tokenCountsDiffer =
    dataA !== null &&
    dataB !== null &&
    viewA.tokens.length !== viewB.tokens.length;

  const diffResult = useMemo(() => {
    if (!dataA || !dataB || tokenCountsDiffer) {
      return null;
    }
    const matrix = computeDifferenceMatrix(viewA.matrix, viewB.matrix);
    if (!matrix) return null;
    return {
      matrix,
      tokens: buildComparisonTokens(viewA.tokens, viewB.tokens),
      maxAbs: computeMaxAbsDiff(matrix),
    };
  }, [dataA, dataB, tokenCountsDiffer, viewA, viewB]);

  return (
    <div className="compare-container">
      <section className="panel input-panel" aria-label="Compare Inputs">
        <div className="examples-bar">
          <span className="examples-label">Quick-load pairs:</span>
          <div className="examples-list">
            {EXAMPLE_PAIRS.map((pair) => (
              <button
                key={pair.label}
                type="button"
                className="example-btn"
                onClick={() => handleExampleClick(pair)}
                disabled={loading}
              >
                {pair.label}
              </button>
            ))}
          </div>
        </div>

        <form className="compare-form" onSubmit={handleSubmit}>
          <div className="compare-inputs-grid">
            <div>
              <label className="field-label" htmlFor="compare-sentence-a">
                Sentence A
              </label>
              <input
                id="compare-sentence-a"
                type="text"
                className="sentence-textbox"
                value={sentenceA}
                onChange={(e) => setSentenceA(e.target.value)}
                placeholder="Enter Sentence A..."
                disabled={loading}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="compare-sentence-b">
                Sentence B
              </label>
              <input
                id="compare-sentence-b"
                type="text"
                className="sentence-textbox"
                value={sentenceB}
                onChange={(e) => setSentenceB(e.target.value)}
                placeholder="Enter Sentence B..."
                disabled={loading}
              />
            </div>
          </div>

          <div className="compare-submit-row">
            <button
              type="submit"
              className="analyze-button"
              disabled={loading}
            >
              {loading ? "Analyzing Both..." : "Analyze Both"}
            </button>
            {dataA && dataB && (
              <span className="status-pill">
                Cached A ({dataA.seq_len} tokens) &amp; B ({dataB.seq_len}{" "}
                tokens) &bull; {source}
              </span>
            )}
          </div>
        </form>

        {error && (
          <div className="error-banner" role="alert">
            <strong>Error:</strong> {error}
          </div>
        )}
      </section>

      <Controls
        layer={layer}
        numLayers={dataA?.num_layers ?? 12}
        onLayerChange={onLayerChange}
        head={head}
        numHeads={dataA?.num_heads ?? 12}
        onHeadChange={onHeadChange}
        source={source}
        onSourceChange={handleSourceSwitch}
        hideSpecialTokens={hideSpecialTokens}
        onHideSpecialTokensChange={(hide) => {
          onHideSpecialTokensChange(hide);
          setFocusedRow(null);
        }}
        disabled={loading}
      />

      {dataA && dataB ? (
        <>
          <section className="panel" aria-label="Side-by-Side Heatmaps">
            <div className="heatmap-panel-header">
              <h2>
                Side-by-Side: Layer {layer} &bull;{" "}
                {head === "mean" ? "Mean of All Heads" : `Head ${head}`}
              </h2>
            </div>

            <Legend mode="attention" />

            <div className="compare-heatmaps-grid">
              <div className="compare-card">
                <div className="compare-card-header">
                  <h3>Sentence A ({viewA.tokens.length} tokens)</h3>
                  <span className="sentence-preview">
                    &ldquo;{dataA.sentence}&rdquo;
                  </span>
                </div>
                <Heatmap
                  matrix={viewA.matrix}
                  tokens={viewA.tokens}
                  selectedRow={focusedRow}
                  onSelectRow={setFocusedRow}
                  maxCellSize={34}
                />
              </div>

              <div className="compare-card">
                <div className="compare-card-header">
                  <h3>Sentence B ({viewB.tokens.length} tokens)</h3>
                  <span className="sentence-preview">
                    &ldquo;{dataB.sentence}&rdquo;
                  </span>
                </div>
                <Heatmap
                  matrix={viewB.matrix}
                  tokens={viewB.tokens}
                  selectedRow={focusedRow}
                  onSelectRow={setFocusedRow}
                  maxCellSize={34}
                />
              </div>
            </div>
          </section>

          <RowFocusChart
            tokensA={viewA.tokens}
            matrixA={viewA.matrix}
            tokensB={viewB.tokens}
            matrixB={viewB.matrix}
            focusedRow={focusedRow ?? 0}
            onSelectRow={(row) => setFocusedRow(row)}
          />

          {tokenCountsDiffer ? (
            <div className="notice-banner" role="status">
              <strong>Token-count mismatch:</strong> Sentence A has{" "}
              {viewA.tokens.length} tokens and Sentence B has{" "}
              {viewB.tokens.length} tokens, so a position-by-position Difference
              (B &minus; A) matrix cannot be computed. Use the Row Focus bar
              chart above to compare individual token distributions.
            </div>
          ) : (
            diffResult && (
              <section
                className="panel heatmap-panel"
                aria-label="Difference Heatmap"
              >
                <div className="heatmap-panel-header">
                  <h2>
                    Difference (B &minus; A): Layer {layer} &bull;{" "}
                    {head === "mean" ? "Mean of All Heads" : `Head ${head}`}
                  </h2>
                  <span className="helper-note">
                    Max |B &minus; A|: {diffResult.maxAbs.toFixed(4)}
                  </span>
                </div>

                <p className="helper-note diff-note">
                  <strong>Position-by-position note:</strong> Cells are only
                  comparable position-by-position&mdash;cell (i, j) shows
                  Sentence B&apos;s attention at token index (i, j) minus
                  Sentence A&apos;s attention at token index (i, j).
                </p>

                <Legend mode="difference" maxAbsDiff={diffResult.maxAbs} />

                <Heatmap
                  matrix={diffResult.matrix}
                  tokens={diffResult.tokens}
                  selectedRow={focusedRow}
                  onSelectRow={setFocusedRow}
                  mode="difference"
                  maxAbsDiff={diffResult.maxAbs}
                />
              </section>
            )
          )}
        </>
      ) : (
        <section className="panel">
          <div className="empty-state">
            Choose a quick-load pair or enter Sentence A and Sentence B above,
            then click <strong>Analyze Both</strong>.
          </div>
        </section>
      )}
    </div>
  );
}
