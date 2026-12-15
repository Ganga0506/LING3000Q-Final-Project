import type { FormEvent } from "react";

interface SentenceInputProps {
  sentence: string;
  onSentenceChange: (value: string) => void;
  onAnalyze: () => void;
  loading: boolean;
  error: string | null;
}

export function SentenceInput({
  sentence,
  onSentenceChange,
  onAnalyze,
  loading,
  error,
}: SentenceInputProps) {
  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    onAnalyze();
  }

  return (
    <section className="panel input-panel" aria-label="Sentence Input">
      <form className="sentence-form" onSubmit={handleSubmit}>
        <label className="field-label" htmlFor="sentence-input">
          Sentence to analyze (up to 64 WordPiece tokens)
        </label>
        <div className="input-row">
          <input
            id="sentence-input"
            type="text"
            className="sentence-textbox"
            value={sentence}
            onChange={(e) => onSentenceChange(e.target.value)}
            placeholder="Enter a sentence..."
            disabled={loading}
          />
          <button
            type="submit"
            className="analyze-button"
            disabled={loading}
          >
            {loading ? "Analyzing..." : "Analyze"}
          </button>
        </div>
      </form>

      {error && (
        <div className="error-banner" role="alert">
          <strong>Error:</strong> {error}
        </div>
      )}
    </section>
  );
}
