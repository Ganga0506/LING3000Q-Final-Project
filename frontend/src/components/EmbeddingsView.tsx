import { useCallback, useEffect, useState, type FormEvent } from "react";
import { fetchContextualEmbeddings, type EmbeddingsResponse } from "../api";
import { LayerSimilarityChart } from "./LayerSimilarityChart";
import { PcaScatterPlot } from "./PcaScatterPlot";
import { SimilarityMatrix } from "./SimilarityMatrix";

interface EmbeddingPreset {
  label: string;
  targetWord: string;
  sentences: string[];
}

const EMBEDDING_PRESETS: EmbeddingPreset[] = [
  {
    label: '"bank" (4 senses)',
    targetWord: "bank",
    sentences: [
      "I sat on the river bank watching the water.",
      "She deposited cash at the local bank.",
      "He donated at the blood bank downtown.",
      "The plane began to bank sharply left.",
    ],
  },
  {
    label: '"bat" (baseball / animal)',
    targetWord: "bat",
    sentences: [
      "He swung the wooden bat at the fastball.",
      "A nocturnal bat flew out of the cave.",
    ],
  },
  {
    label: '"light" (weight / brightness)',
    targetWord: "light",
    sentences: [
      "This empty cardboard box is very light.",
      "Turn on the overhead light in the kitchen.",
    ],
  },
];

interface EmbeddingsViewProps {
  initialTargetWord?: string;
  initialSentences?: string[];
  autoAnalyze?: boolean;
}

export function EmbeddingsView({
  initialTargetWord,
  initialSentences,
  autoAnalyze = false,
}: EmbeddingsViewProps) {
  const startWord = initialTargetWord ?? EMBEDDING_PRESETS[0].targetWord;
  const startSentences = initialSentences ?? EMBEDDING_PRESETS[0].sentences;

  const [targetWord, setTargetWord] = useState(startWord);
  const [sentences, setSentences] = useState<string[]>(startSentences);
  const [layer, setLayer] = useState<number>(12);
  const [data, setData] = useState<EmbeddingsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!autoAnalyze) return;
    let cancelled = false;
    fetchContextualEmbeddings(startSentences, startWord, 12)
      .then((res) => {
        if (cancelled) return;
        setData(res);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to analyze contextual embeddings.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [autoAnalyze, startSentences, startWord]);

  const runAnalysis = useCallback(
    async (
      nextSentences: string[],
      nextWord: string,
      nextLayer: number,
    ) => {
      const cleanWord = nextWord.trim();
      if (!cleanWord) {
        setError("Target word must not be empty.");
        return;
      }
      if (nextSentences.some((s) => !s.trim())) {
        setError("All sentence fields must be non-empty.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const result = await fetchContextualEmbeddings(
          nextSentences,
          cleanWord,
          nextLayer,
        );
        setData(result);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to analyze contextual embeddings.",
        );
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void runAnalysis(sentences, targetWord, layer);
  }

  function handlePresetClick(preset: EmbeddingPreset) {
    setTargetWord(preset.targetWord);
    setSentences(preset.sentences);
    void runAnalysis(preset.sentences, preset.targetWord, layer);
  }

  function handleLayerChange(nextLayer: number) {
    setLayer(nextLayer);
    if (data) {
      void runAnalysis(sentences, targetWord, nextLayer);
    }
  }

  function handleSentenceChange(index: number, value: string) {
    setSentences((prev) => prev.map((s, idx) => (idx === index ? value : s)));
  }

  function handleAddSentence() {
    if (sentences.length >= 8) return;
    setSentences((prev) => [...prev, ""]);
  }

  function handleRemoveSentence(index: number) {
    if (sentences.length <= 2) return;
    setSentences((prev) => prev.filter((_, idx) => idx !== index));
  }

  return (
    <div className="compare-container">
      <section className="panel input-panel" aria-label="Embeddings Input">
        <div className="examples-bar">
          <span className="examples-label">Quick-load presets:</span>
          <div className="examples-list">
            {EMBEDDING_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className="example-btn"
                onClick={() => handlePresetClick(preset)}
                disabled={loading}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="embeddings-top-controls">
            <div>
              <label className="field-label" htmlFor="target-word-input">
                Target word
              </label>
              <input
                id="target-word-input"
                type="text"
                className="sentence-textbox"
                value={targetWord}
                onChange={(e) => setTargetWord(e.target.value)}
                placeholder="e.g. bank"
                disabled={loading}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="embedding-layer-select">
                Hidden state layer (0 = embeddings, 1&ndash;12 = encoder)
              </label>
              <select
                id="embedding-layer-select"
                className="control-select"
                value={layer}
                onChange={(e) => handleLayerChange(Number(e.target.value))}
                disabled={loading}
              >
                <option value={0}>Layer 0 (Input Embeddings)</option>
                {Array.from({ length: 12 }, (_, idx) => idx + 1).map((l) => (
                  <option key={l} value={l}>
                    Layer {l} (Encoder Layer {l})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="sentence-list-header">
            <span className="field-label">
              Sentences ({sentences.length}/8, minimum 2)
            </span>
            <button
              type="button"
              className="example-btn"
              onClick={handleAddSentence}
              disabled={loading || sentences.length >= 8}
            >
              + Add sentence
            </button>
          </div>

          <div className="embedding-sentences-list">
            {sentences.map((sentence, idx) => (
              <div key={idx} className="embedding-sentence-row">
                <span className="sentence-badge">S{idx + 1}</span>
                <input
                  type="text"
                  className="sentence-textbox"
                  aria-label={`Sentence ${idx + 1}`}
                  value={sentence}
                  onChange={(e) => handleSentenceChange(idx, e.target.value)}
                  placeholder={`Enter sentence ${idx + 1} containing "${targetWord || "target"}"...`}
                  disabled={loading}
                />
                <button
                  type="button"
                  className="remove-btn"
                  onClick={() => handleRemoveSentence(idx)}
                  disabled={loading || sentences.length <= 2}
                  title={
                    sentences.length <= 2
                      ? "At least 2 sentences are required"
                      : `Remove Sentence ${idx + 1}`
                  }
                >
                  Remove
                </button>
              </div>
            ))}
          </div>

          <div className="compare-submit-row">
            <button
              type="submit"
              className="analyze-button"
              disabled={loading}
            >
              {loading ? "Analyzing Embeddings..." : "Analyze Embeddings"}
            </button>
          </div>
        </form>

        {error && (
          <div className="error-banner" role="alert">
            <strong>Error:</strong> {error}
          </div>
        )}
      </section>

      <div className="info-note-banner">
        <strong>How to read BERT cosine similarities:</strong> Raw cosine
        similarities between BERT embeddings tend to be high overall (known as
        representation anisotropy), so focus on the{" "}
        <strong>relative differences</strong> between sentence pairs and how
        they diverge across layers—not the absolute numbers.
      </div>

      {data ? (
        <>
          {data.subword_note && (
            <div className="notice-banner" role="status">
              <strong>Subword note:</strong> {data.subword_note}
            </div>
          )}

          <div className="embeddings-charts-grid">
            <SimilarityMatrix
              matrix={data.similarity_matrix}
              sentences={data.sentences}
              layer={data.layer}
            />

            <PcaScatterPlot
              pca={data.pca}
              pcaMessage={data.pca_message}
              sentences={data.sentences}
              layer={data.layer}
            />
          </div>

          <LayerSimilarityChart
            pairCurves={data.pair_curves}
            sentences={data.sentences}
            selectedLayer={data.layer}
          />
        </>
      ) : (
        <section className="panel">
          <div className="empty-state">
            Choose a preset or enter a target word and 2&ndash;8 sentences, then
            click <strong>Analyze Embeddings</strong>.
          </div>
        </section>
      )}
    </div>
  );
}
