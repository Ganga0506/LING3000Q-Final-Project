export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export type AttentionSource = "scratch" | "huggingface";
export type HeadSelection = number | "mean";
export type TokenKind = "cls" | "sep" | "subword" | "special" | "word";

export interface TokenDetail {
  index: number;
  token: string;
  token_id: number;
  kind: TokenKind;
  is_cls: boolean;
  is_sep: boolean;
  is_special: boolean;
  is_subword: boolean;
  display_token: string;
}

export interface AttentionAllResponse {
  sentence: string;
  source: AttentionSource;
  num_layers: number;
  num_heads: number;
  seq_len: number;
  tokens: string[];
  token_kinds: TokenKind[];
  display_tokens: string[];
  token_details: TokenDetail[];
  attentions: number[][][][];
}

export interface EmbeddingSentenceMatch {
  index: number;
  sentence: string;
  tokens: string[];
  token_positions: number[];
  matched_tokens: string[];
  averaged_subwords: boolean;
  occurrence_index: number;
  total_occurrences: number;
}

export interface EmbeddingPairCurve {
  i: number;
  j: number;
  label: string;
  similarities: number[];
}

export interface PcaPoint {
  index: number;
  x: number;
  y: number;
}

export interface PcaProjection {
  points: PcaPoint[];
  explained_variance_ratio: [number, number];
}

export interface EmbeddingsResponse {
  target_word: string;
  layer: number;
  num_layers: number;
  sentences: EmbeddingSentenceMatch[];
  similarity_matrix: number[][];
  similarity_by_layer: number[][][];
  pair_curves: EmbeddingPairCurve[];
  pca: PcaProjection | null;
  pca_message: string | null;
  subword_note: string | null;
}

export interface PresetCategory {
  id: string;
  label: string;
}

export interface PresetItem {
  id: string;
  category: string;
  title: string;
  sentences: string[];
  target_word: string | null;
  what_to_look_for: string;
  suggested_view: "single" | "compare" | "embeddings";
}

export interface PresetsResponse {
  categories: PresetCategory[];
  presets: PresetItem[];
}

export interface SweepHeadScore {
  layer: number;
  head: number;
  attention: number;
}

export interface SweepTargetStats {
  target_index: number;
  token: string;
  display_token: string;
  mean: number;
  std: number;
  top_heads: SweepHeadScore[];
  grid: number[][];
}

export interface SweepEntry {
  layer: number;
  head: number;
  renormalized_row_sum: number;
  target_attentions: number[];
}

export interface SweepResponse {
  sentence: string;
  source: AttentionSource;
  tokens: string[];
  token_details: TokenDetail[];
  query_index: number;
  query_token: string;
  query_display_token: string;
  target_indices: number[];
  entries: SweepEntry[];
  per_target: SweepTargetStats[];
  difference_grid: number[][] | null;
  max_abs_diff: number | null;
}

function formatApiError(status: number, body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      return detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg: unknown }).msg);
          }
          return JSON.stringify(item);
        })
        .join("; ");
    }
  }
  return `Request failed with status ${status}.`;
}

export async function fetchAllAttention(
  sentence: string,
  source: AttentionSource,
): Promise<AttentionAllResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/attention/all`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sentence, source }),
    });
  } catch {
    throw new Error(
      `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running (uvicorn backend.main:app --reload).`,
    );
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(formatApiError(response.status, payload));
  }

  return payload as AttentionAllResponse;
}

export async function fetchContextualEmbeddings(
  sentences: string[],
  targetWord: string,
  layer: number,
): Promise<EmbeddingsResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/embeddings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sentences,
        target_word: targetWord,
        layer,
      }),
    });
  } catch {
    throw new Error(
      `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running (uvicorn backend.main:app --reload).`,
    );
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(formatApiError(response.status, payload));
  }

  return payload as EmbeddingsResponse;
}

export async function fetchPresets(): Promise<PresetsResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/presets`);
  } catch {
    throw new Error(
      `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running (uvicorn backend.main:app --reload).`,
    );
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(formatApiError(response.status, payload));
  }

  return payload as PresetsResponse;
}

export async function fetchHeadSweep(
  sentence: string,
  queryIndex: number,
  targetIndices: number[],
  source: AttentionSource,
): Promise<SweepResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/sweep`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sentence,
        query_index: queryIndex,
        target_indices: targetIndices,
        source,
      }),
    });
  } catch {
    throw new Error(
      `Unable to reach the backend at ${API_BASE_URL}. Make sure FastAPI is running (uvicorn backend.main:app --reload).`,
    );
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new Error(formatApiError(response.status, payload));
  }

  return payload as SweepResponse;
}
