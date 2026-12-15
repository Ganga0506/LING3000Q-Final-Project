import { useEffect, useState } from "react";
import {
  fetchPresets,
  type PresetCategory,
  type PresetItem,
} from "../api";

interface PhenomenaViewProps {
  onSelectPreset: (preset: PresetItem) => void;
}

export function PhenomenaView({ onSelectPreset }: PhenomenaViewProps) {
  const [categories, setCategories] = useState<PresetCategory[]>([]);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchPresets()
      .then((res) => {
        if (cancelled) return;
        setCategories(res.categories);
        setPresets(res.presets);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(
          err instanceof Error ? err.message : "Failed to load presets.",
        );
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) {
    return (
      <section className="panel">
        <div className="loading-state">Loading linguistic presets...</div>
      </section>
    );
  }

  if (error) {
    return (
      <section className="panel">
        <div className="error-banner" role="alert">
          <strong>Error:</strong> {error}
        </div>
      </section>
    );
  }

  return (
    <div className="phenomena-container">
      <section className="panel">
        <div className="heatmap-panel-header">
          <div>
            <h2>Linguistic Phenomena Presets</h2>
            <p className="helper-note">
              Pick any example below to load its sentence(s) directly into the
              suggested view with guidance on what to inspect.
            </p>
          </div>
        </div>

        <div className="phenomena-categories">
          {categories.map((cat) => {
            const items = presets.filter((p) => p.category === cat.id);
            return (
              <div key={cat.id} className="phenomenon-section">
                <h3 className="phenomenon-title">{cat.label}</h3>
                <div className="preset-cards-grid">
                  {items.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      className="preset-card"
                      onClick={() => onSelectPreset(preset)}
                    >
                      <div className="preset-card-top">
                        <span className="preset-card-title">
                          {preset.title}
                        </span>
                        <span className="view-badge">
                          {preset.suggested_view}
                        </span>
                      </div>
                      <p className="preset-look-for">
                        {preset.what_to_look_for}
                      </p>
                      <div className="preset-sentences-preview">
                        {preset.sentences.map((s, idx) => (
                          <div key={idx} className="preset-sentence-line">
                            &ldquo;{s}&rdquo;
                          </div>
                        ))}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
