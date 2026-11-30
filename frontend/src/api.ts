import type {
  DatasetUpload,
  EvaluationEvent,
  EvaluationSummary,
  Experiment,
  Inspection,
  Overview,
  ReportFile,
  TournamentResult,
} from './types';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const contentType = response.headers.get('content-type') || '';
  const payload = contentType.includes('application/json')
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const detail = typeof payload === 'object' && payload !== null && 'detail' in payload
      ? String((payload as { detail: unknown }).detail)
      : String(payload || `Request failed (${response.status})`);
    throw new Error(detail);
  }
  return payload as T;
}

export const api = {
  health: () => request<{ status: string; ollama: boolean; model: string }>('/api/health'),
  overview: () => request<Overview>('/api/overview'),
  history: (limit = 50) => request<Experiment[]>(`/api/history?limit=${limit}`),
  deleteExperiment: (id: number) =>
    request<{ message: string }>(`/api/history/${id}`, { method: "DELETE" }),
  clearHistory: () =>
    request<{ message: string; deleted_count: number }>("/api/history", { method: "DELETE" }),
  monitoring: () => request<{ summary: EvaluationSummary; events: EvaluationEvent[] }>('/api/monitoring'),
  reports: () => request<ReportFile[]>('/api/reports'),
  upload: (file: File) => {
    const data = new FormData();
    data.append('file', file);
    return request<DatasetUpload>('/api/datasets/upload', { method: 'POST', body: data });
  },
  inspect: (datasetPath: string, targetColumn: string) =>
    request<{ dataset_name: string; report: Inspection }>('/api/datasets/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_path: datasetPath, target_column: targetColumn }),
    }),
  runTournament: (payload: { dataset_path: string; target_column: string; drop_columns: string[] }) =>
    request<TournamentResult>('/api/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};

export function downloadUrl(path: string): string {
  return path.startsWith('/') ? path : `/${path}`;
}
