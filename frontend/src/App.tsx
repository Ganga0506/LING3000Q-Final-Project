import { useCallback, useEffect, useMemo, useState } from "react";
import {
  fetchAllAttention,
  type AttentionAllResponse,
  type AttentionSource,
  type HeadSelection,
  type PresetItem,
} from "./api";
import { CaveatBanner } from "./components/CaveatBanner";
import { CompareView } from "./components/CompareView";
import { Controls } from "./components/Controls";
import { EmbeddingsView } from "./components/EmbeddingsView";
import { HeadSweepPanel } from "./components/HeadSweepPanel";
import { Heatmap } from "./components/Heatmap";
import { Legend } from "./components/Legend";
import { PhenomenaView } from "./components/PhenomenaView";
import { SentenceInput } from "./components/SentenceInput";
import {
  computeHeadMatrix,
  filterAndRenormalizeMatrix,
} from "./utils/attention";
import "./App.css";

const DEFAULT_SENTENCE = "The dog chased the cat because it was excited.";
type ViewMode = "single" | "compare" | "embeddings" | "phenomena";

export function App() {
  const [mode, setMode] = useState<ViewMode>("single");

  const [sentenceInput, setSentenceInput] = useState(DEFAULT_SENTENCE);
  const [analyzedSentence, setAnalyzedSentence] = useState(DEFAULT_SENTENCE);
  const [layer, setLayer] = useState<number>(5);
  const [head, setHead] = useState<HeadSelection>(3);
  const [source, setSource] = useState<AttentionSource>("scratch");
  const [hideSpecialTokens, setHideSpecialTokens] = useState<boolean>(false);

  const [data, setData] = useState<AttentionAllResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedRow, setSelectedRow] = useState<number | null>(null);

  const [activePreset, setActivePreset] = useState<PresetItem | null>(null);
  const [comparePreset, setComparePreset] = useState<{
    key: number;
    sentenceA: string;
    sentenceB: string;
  } | null>(null);
  const [embeddingsPreset, setEmbeddingsPreset] = useState<{
    key: number;
    targetWord: string;
    sentences: string[];
  } | null>(null);

  const runAnalysis = useCallback(
    async (targetSentence: string, targetSource: AttentionSource) => {
      const trimmed = targetSentence.trim();
      if (!trimmed) {
        setError("Please enter a non-empty sentence.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const result = await fetchAllAttention(trimmed, targetSource);
        setData(result);
        setAnalyzedSentence(result.sentence);
        setSelectedRow(null);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load attention data.",
        );
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    fetchAllAttention(DEFAULT_SENTENCE, "scratch")
      .then((result) => {
        if (cancelled) return;
        setData(result);
        setAnalyzedSentence(result.sentence);
        setSelectedRow(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(
          err instanceof Error ? err.message : "Failed to load attention data.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function handleAnalyze() {
    void runAnalysis(sentenceInput, source);
  }

  function handleSourceChange(nextSource: AttentionSource) {
    if (nextSource === source) return;
    setSource(nextSource);
    const target = sentenceInput.trim() || analyzedSentence;
    void runAnalysis(target, nextSource);
  }

  function handleToggleSpecialTokens(hide: boolean) {
    setHideSpecialTokens(hide);
    setSelectedRow(null);
  }

  function handleSelectPreset(preset: PresetItem) {
    setActivePreset(preset);
    if (preset.suggested_view === "single") {
      const target = preset.sentences[0] ?? DEFAULT_SENTENCE;
      setSentenceInput(target);
      setMode("single");
      void runAnalysis(target, source);
    } else if (preset.suggested_view === "compare") {
      setComparePreset((prev) => ({
        key: (prev?.key ?? 0) + 1,
        sentenceA: preset.sentences[0] ?? "",
        sentenceB: preset.sentences[1] ?? preset.sentences[0] ?? "",
      }));
      setMode("compare");
    } else {
      setEmbeddingsPreset((prev) => ({
        key: (prev?.key ?? 0) + 1,
        targetWord: preset.target_word ?? "",
        sentences: preset.sentences,
      }));
      setMode("embeddings");
    }
  }

  const activeView = useMemo(() => {
    if (!data) {
      return { matrix: [], tokens: [] };
    }
    const headMatrix = computeHeadMatrix(data.attentions, layer, head);
    return filterAndRenormalizeMatrix(
      headMatrix,
      data.token_details,
      hideSpecialTokens,
    );
  }, [data, layer, head, hideSpecialTokens]);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Interactive Transformer Attention Visualizer</h1>
          <p className="subtitle">
            Inspect how <code>bert-base-uncased</code> distributes attention
            across WordPiece tokens using our from-scratch PyTorch
            implementation or Hugging Face&apos;s output.
          </p>
        </div>

        <div className="header-actions">
          <div className="mode-tabs" role="tablist" aria-label="View Mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "single"}
              className={`mode-tab ${mode === "single" ? "active" : ""}`}
              onClick={() => setMode("single")}
            >
              Single Sentence
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "compare"}
              className={`mode-tab ${mode === "compare" ? "active" : ""}`}
              onClick={() => setMode("compare")}
            >
              Compare
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "embeddings"}
              className={`mode-tab ${mode === "embeddings" ? "active" : ""}`}
              onClick={() => setMode("embeddings")}
            >
              Embeddings
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "phenomena"}
              className={`mode-tab ${mode === "phenomena" ? "active" : ""}`}
              onClick={() => setMode("phenomena")}
            >
              Phenomena
            </button>
          </div>
          {mode === "single" && data && (
            <div
              className="status-pill"
              title="Full 12x12 tensor is cached in memory"
            >
              Cached {data.num_layers}&times;{data.num_heads} tensor &bull;{" "}
              {data.seq_len} tokens ({data.source})
            </div>
          )}
        </div>
      </header>

      <main className="main-content">
        <CaveatBanner />

        {activePreset && mode === activePreset.suggested_view && (
          <div className="preset-active-banner" role="region" aria-label="Active Preset Guide">
            <div>
              <strong>{activePreset.title}</strong>
              <p className="preset-active-text">
                <strong>What to look for:</strong>{" "}
                {activePreset.what_to_look_for}
              </p>
            </div>
            <div className="preset-active-actions">
              <button
                type="button"
                className="example-btn"
                onClick={() => setMode("phenomena")}
              >
                All presets
              </button>
              <button
                type="button"
                className="remove-btn"
                onClick={() => setActivePreset(null)}
                aria-label="Dismiss preset guide"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        {mode === "single" ? (
          <>
            <SentenceInput
              sentence={sentenceInput}
              onSentenceChange={setSentenceInput}
              onAnalyze={handleAnalyze}
              loading={loading}
              error={error}
            />

            <Controls
              layer={layer}
              numLayers={data?.num_layers ?? 12}
              onLayerChange={setLayer}
              head={head}
              numHeads={data?.num_heads ?? 12}
              onHeadChange={setHead}
              source={source}
              onSourceChange={handleSourceChange}
              hideSpecialTokens={hideSpecialTokens}
              onHideSpecialTokensChange={handleToggleSpecialTokens}
              disabled={loading}
            />

            <section
              className="panel heatmap-panel"
              aria-label="Attention Heatmap"
            >
              <div className="heatmap-panel-header">
                <h2>
                  Layer {layer} &bull;{" "}
                  {head === "mean" ? "Mean of All Heads" : `Head ${head}`}
                </h2>
                {data && (
                  <span className="sentence-preview">
                    &ldquo;{data.sentence}&rdquo;
                  </span>
                )}
              </div>

              <Legend />

              {loading && !data ? (
                <div className="loading-state">
                  Loading BERT attention weights...
                </div>
              ) : data ? (
                <Heatmap
                  matrix={activeView.matrix}
                  tokens={activeView.tokens}
                  selectedRow={selectedRow}
                  onSelectRow={setSelectedRow}
                />
              ) : (
                <div className="empty-state">
                  Enter a sentence above and click <strong>Analyze</strong> to
                  view attention weights.
                </div>
              )}
            </section>

            {data && (
              <HeadSweepPanel
                key={data.sentence}
                sentence={data.sentence}
                tokenDetails={data.token_details}
                source={source}
                activeLayer={layer}
                activeHead={head}
                onSelectLayerHead={(nextLayer, nextHead) => {
                  setLayer(nextLayer);
                  setHead(nextHead);
                }}
              />
            )}
          </>
        ) : mode === "compare" ? (
          <CompareView
            key={comparePreset ? `compare-${comparePreset.key}` : "compare-default"}
            layer={layer}
            onLayerChange={setLayer}
            head={head}
            onHeadChange={setHead}
            source={source}
            onSourceChange={setSource}
            hideSpecialTokens={hideSpecialTokens}
            onHideSpecialTokensChange={setHideSpecialTokens}
            initialSentenceA={comparePreset?.sentenceA}
            initialSentenceB={comparePreset?.sentenceB}
            autoAnalyze={comparePreset !== null}
          />
        ) : mode === "embeddings" ? (
          <EmbeddingsView
            key={embeddingsPreset ? `emb-${embeddingsPreset.key}` : "emb-default"}
            initialTargetWord={embeddingsPreset?.targetWord}
            initialSentences={embeddingsPreset?.sentences}
            autoAnalyze={embeddingsPreset !== null}
          />
        ) : (
          <PhenomenaView onSelectPreset={handleSelectPreset} />
        )}
      </main>
    </div>
  );
}

export default App;
