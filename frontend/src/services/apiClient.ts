import {
  ConfigResponse,
  ErrorResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  QueryRequest,
  QueryResponse,
} from "../types/api";

const RAW_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://localhost:8000";
const RAW_V1_PREFIX =
  import.meta.env.VITE_API_V1_PREFIX?.trim() || "/api/v1";

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");
export const API_V1_PREFIX = RAW_V1_PREFIX.startsWith("/")
  ? RAW_V1_PREFIX.replace(/\/+$/, "")
  : `/${RAW_V1_PREFIX.replace(/\/+$/, "")}`;

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details?: unknown;
  public readonly requestId?: string | null;
  public readonly isNetworkError: boolean;

  constructor(params: {
    message: string;
    status?: number;
    code?: string;
    details?: unknown;
    requestId?: string | null;
    isNetworkError?: boolean;
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.status = params.status ?? 0;
    this.code = params.code ?? "API_ERROR";
    this.details = params.details;
    this.requestId = params.requestId ?? null;
    this.isNetworkError = params.isNetworkError ?? false;
  }
}

function generateRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

async function requestJson<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<{ data: T; requestId: string | null }> {
  const { timeoutMs = 15000, headers, ...fetchOptions } = options;
  const controller = new AbortController();
  const timeoutHandle = window.setTimeout(() => controller.abort(), timeoutMs);
  const clientRequestId = generateRequestId();

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...fetchOptions,
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": clientRequestId,
        ...(headers ?? {}),
      },
      signal: controller.signal,
    });

    const responseRequestId =
      response.headers.get("X-Request-ID") ?? clientRequestId;

    let body: unknown = null;
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      body = await response.json();
    } else {
      const text = await response.text();
      body = text ? { message: text } : null;
    }

    if (!response.ok) {
      const errBody = body as Partial<ErrorResponse> | null;
      const errDetail = errBody?.error;
      throw new ApiClientError({
        message:
          errDetail?.message ||
          `Request failed with status ${response.status}`,
        status: response.status,
        code: errDetail?.code || `HTTP_${response.status}`,
        details: errDetail?.details,
        requestId: errBody?.request_id ?? responseRequestId,
        isNetworkError: false,
      });
    }

    return {
      data: body as T,
      requestId: responseRequestId,
    };
  } catch (error) {
    if (error instanceof ApiClientError) {
      throw error;
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiClientError({
        message: "The request timed out while waiting for the server.",
        status: 504,
        code: "CLIENT_TIMEOUT",
        isNetworkError: true,
      });
    }
    throw new ApiClientError({
      message:
        "Unable to reach the backend server. Please verify it is running.",
      status: 0,
      code: "NETWORK_UNREACHABLE",
      isNetworkError: true,
    });
  } finally {
    window.clearTimeout(timeoutHandle);
  }
}

export async function fetchBackendHealth(): Promise<HealthResponse> {
  const { data } = await requestJson<HealthResponse>("/health", {
    method: "GET",
    timeoutMs: 4500,
  });
  return data;
}

export async function fetchBackendConfig(): Promise<ConfigResponse> {
  const { data } = await requestJson<ConfigResponse>(
    `${API_V1_PREFIX}/config`,
    {
      method: "GET",
      timeoutMs: 5000,
    }
  );
  return data;
}

export async function submitQuery(
  payload: QueryRequest
): Promise<{ data: QueryResponse; requestId: string | null }> {
  // Enforce exact QueryRequest schema fields (backend uses extra="forbid")
  const sanitizedPayload: QueryRequest = {
    query: payload.query.trim(),
    language: payload.language.trim().toLowerCase(),
    ...(payload.session_id ? { session_id: payload.session_id.slice(0, 128) } : {}),
    ...(payload.metadata ? { metadata: payload.metadata } : {}),
  };

  return requestJson<QueryResponse>(`${API_V1_PREFIX}/query`, {
    method: "POST",
    body: JSON.stringify(sanitizedPayload),
    timeoutMs: 120000,
  });
}

export async function submitFeedback(
  payload: FeedbackRequest
): Promise<FeedbackResponse> {
  // Enforce exact FeedbackRequest schema fields (backend uses extra="forbid")
  const sanitizedPayload: FeedbackRequest = {
    query: payload.query.trim().slice(0, 2000),
    language: payload.language.trim().toLowerCase(),
    rating: Math.min(5, Math.max(1, Math.round(payload.rating))),
    ...(payload.helpful !== undefined ? { helpful: payload.helpful } : {}),
    ...(payload.answer ? { answer: payload.answer.trim().slice(0, 5000) } : {}),
    ...(payload.query_id ? { query_id: payload.query_id.slice(0, 128) } : {}),
    ...(payload.category ? { category: payload.category } : {}),
    ...(payload.comment
      ? { comment: payload.comment.trim().slice(0, 2000) }
      : {}),
  };

  const { data } = await requestJson<FeedbackResponse>(
    `${API_V1_PREFIX}/feedback`,
    {
      method: "POST",
      body: JSON.stringify(sanitizedPayload),
      timeoutMs: 10000,
    }
  );
  return data;
}
