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
