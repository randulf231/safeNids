// Typed client for the FastAPI backend (src/nids/api.py).
//
// Static mode (VITE_STATIC=1, used for GitHub Pages): there is no backend, so every GET is read from
// JSON files that `python -m nids.export_static` wrote into public/api-static, and /api/sample picks
// from a list of real test packets already classified by the model.

export const STATIC = import.meta.env.VITE_STATIC === "1";

/** URL of a file in web/public, correct under any base path (e.g. /safeNids/ on GitHub Pages). */
export const asset = (path: string) => import.meta.env.BASE_URL + path.replace(/^\//, "");

function staticUrl(apiPath: string): string {
  return asset(`api-static/${apiPath.replace(/^\/api\//, "").split("?")[0]}.json`);
}

export interface Health {
  status: string;
  labeled_data: boolean;
  features: boolean;
  runs: string[];
}

export interface DataSummary {
  captures: number;
  messages: number;
  attack_messages: number;
  attack_windows: number;
  log_rows_dropped: number;
  by_label: { label: string; packets: number }[];
  by_scenario: { scenario: string; benign: number; attack: number; captures: number }[];
  split: {
    counts: Record<string, Record<string, number>> | null;
    rows: number | null;
    excluded_days: [string, string][];
    features: string[];
  };
}

export interface RunSummary {
  name: string;
  detection_f1: number;
  macro_f1: number;
  seed: number | null;
}

export interface ClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface RunMetrics {
  name: string;
  detection: { precision: number; recall: number; f1: number; false_positive_rate: number };
  accuracy: number;
  macro_f1: number;
  per_class: ClassMetric[];
  confusion: { labels: string[]; matrix: number[][] };
  cost: {
    params: number;
    model_kb: number;
    latency_ms_single: number;
    throughput_kpps_batched: number;
    train_seconds: number;
    best_epoch: number;
    cpu_threads: number;
  };
  history: { epoch: number; train_loss: number; val_macro_f1: number; elapsed_s: number }[];
  train_class_counts: Record<string, number>;
}

export interface Prediction {
  predicted: string;
  is_attack: boolean;
  confidence: number;
  probabilities: { label: string; p: number }[];
}

export interface Sample extends Prediction {
  index: number;
  true_label: string;
  scenario: string;
  timestamp: number;
  pool_size: number;
  features: Record<string, number>;
}

export interface TeamMember {
  id: string;
  name: string;
  photo_version: number | null;
}

export interface Team {
  members: TeamMember[];
  can_edit: boolean;
}

export interface Budget {
  l2_mean: number;
  l2_max: number;
  l0_mean: number;
  linf_mean: number;
}

export interface AttackPoint {
  epsilon: number;
  evasion_rate: number;
  budget: Budget;
  per_family: Record<string, { n: number; evasion_rate: number }>;
}

export interface AttackResults {
  run: string;
  pgd_steps: number;
  seed: number;
  test_attacks: number;
  clean_detected: number;
  clean_detection_recall: number;
  epsilons: number[];
  attacks: { fgsm: AttackPoint[]; pgd: AttackPoint[] };
}

export interface Stat {
  mean: number | null;
  std: number | null;
  n: number;
}

export interface DefenseAttackRow {
  epsilon: number;
  evasion_rate: Stat;
  robust_recall: Stat;
  robust_f1: Stat;
  l2_mean: Stat;
  l0_mean: Stat;
}

export interface DefenseEntry {
  runs: string[];
  config: { name: string; eps?: number; adv_steps?: number; noise_sigma?: number };
  clean: Record<"detection_f1" | "detection_recall" | "detection_precision" | "false_positive_rate" | "macro_f1" | "accuracy", Stat>;
  attack: { fgsm: DefenseAttackRow[]; pgd: DefenseAttackRow[] };
  per_family_pgd_max_eps: Record<string, { n: number; evasion_rate: Stat }>;
  cost: {
    params: number;
    model_kb: number;
    latency_ms: Stat;
    throughput_kpps: Stat;
    train_seconds: Stat;
    peak_train_mb: Stat;
    best_epoch: Stat;
    time_to_best_s: Stat;
  };
}

export interface DefenseSummary {
  test_attacks: number;
  test_benign: number;
  epsilons: number[];
  defenses: Partial<Record<"none" | "noise" | "adv", DefenseEntry>>;
}

export interface Meta {
  classes: string[];
  benign: string;
  features: string[];
  mutable_features: { feature: string; move: "increase" | "decrease" | "either" }[];
}

async function errorOf(res: Response): Promise<Error> {
  let detail = res.statusText;
  try {
    detail = (await res.json()).detail ?? detail;
  } catch {
    /* not JSON */
  }
  return new Error(`${res.status}: ${detail}`);
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(STATIC ? staticUrl(path) : path);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => get<Health>("/api/health"),
  data: () => get<DataSummary>("/api/data"),
  runs: () => get<RunSummary[]>("/api/runs"),
  run: (name: string) => get<RunMetrics>(`/api/runs/${encodeURIComponent(name)}`),
  team: () => get<Team>("/api/team"),
  uploadPhoto: async (member: string, file: File) => {
    if (STATIC) throw new Error("Photos can only be changed on the computer running SafeNIDS");
    const res = await fetch(`/api/team/${encodeURIComponent(member)}/photo`, {
      method: "POST", body: file, headers: { "Content-Type": file.type || "application/octet-stream" },
    });
    if (!res.ok) throw await errorOf(res);
    return res.json() as Promise<{ id: string; photo_version: number }>;
  },
  sample: async (run: string, label: string, seed: number): Promise<Sample> => {
    if (STATIC) {
      const rows = await get<Sample[]>(`/api/samples/${encodeURIComponent(run)}/${encodeURIComponent(label)}`);
      return rows[seed % rows.length];
    }
    return get<Sample>(`/api/sample?run=${encodeURIComponent(run)}&label=${encodeURIComponent(label)}&seed=${seed}`);
  },
  attacks: (run: string) => get<AttackResults>(`/api/attacks/${encodeURIComponent(run)}`),
  meta: () => get<Meta>("/api/meta"),
  defense: () => get<DefenseSummary>("/api/defense"),
};

/** The run every page shows first: the baseline detector reported in the paper, else the newest run. */
export const BASELINE_RUN = "mlp_seed0";
export function defaultRun(runs: RunSummary[] | undefined): RunSummary | undefined {
  if (!runs?.length) return undefined;
  return runs.find((r) => r.name === BASELINE_RUN) ?? runs[runs.length - 1];
}
