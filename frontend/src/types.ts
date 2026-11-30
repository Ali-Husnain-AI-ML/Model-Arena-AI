export type LeaderboardRow = {
  model_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  training_time?: number;
  confusion_matrix?: number[][];
  status?: string;
  error?: string | null;
};

export type Experiment = {
  id: number;
  dataset_name: string;
  target_column: string;
  best_model: string;
  train_size: number;
  test_size: number;
  created_at: string;
  leaderboard: LeaderboardRow[];
};

export type Overview = {
  total_experiments: number;
  models_evaluated: number;
  success_rate: number;
  latest_best_model: string | null;
  recent_experiments: Experiment[];
};

export type DatasetUpload = {
  dataset_path: string;
  filename: string;
  rows: number;
  columns: string[];
  preview: Record<string, unknown>[];
};

export type Inspection = {
  rows: number;
  columns: number;
  column_names: string[];
  numeric_columns: string[];
  categorical_columns: string[];
  missing_values: Record<string, { count: number; percentage: number }>;
  duplicate_rows: number;
  constant_columns: string[];
  target_column?: string | null;
  target_distribution: Record<string, number>;
  warnings: string[];
};

export type TournamentResult = {
  experiment_id: number;
  dataset_name: string;
  winner: string;
  leaderboard: LeaderboardRow[];
  train_size: number;
  test_size: number;
  excluded_columns: string[];
  report_files?: { status: string; markdown_report: string; json_report: string };
};

export type EvaluationSummary = {
  total_executions: number;
  successful_executions: number;
  failed_executions: number;
  success_rate: number;
};

export type EvaluationEvent = {
  timestamp: string;
  selected_tool: string;
  status: 'success' | 'failure';
  duration_ms: number;
  error: string;
  request_summary: string;
};

export type ReportFile = {
  name: string;
  size: number;
  modified_at: string;
  download_url: string;
};
