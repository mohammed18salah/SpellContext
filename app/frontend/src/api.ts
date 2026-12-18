export type ModelId = 'M0' | 'M1' | 'M2'
export const modelNames: Record<ModelId, string> = { M0: 'Unigram frequency', M1: 'Noisy channel', M2: 'Bigram context' }

export type Token = { index: number; text: string; normalized: string; start: number; end: number; sentence: number }
export type Tokenization = { tokens: Token[]; unknown_indices?: number[] | null }
export type Score = { rank: number; log_score: number | null; log_error_likelihood: number | null;
  left_log_probability: number | null; right_log_probability: number | null; weighted_context: number | null }
export type Candidate = { word: string; edit_distance: number; log_prior: number; unigram_probability: number;
  error_likelihood: number | null; scores: Partial<Record<ModelId, Score>> }
export type Correction = { mode: 'word' | 'context'; original_input: string; observed: string; observed_in_vocabulary: boolean;
  selected_token: Token | null; left_context: string | null; right_context: string | null; candidate_count: number;
  candidates: Candidate[]; top3: Partial<Record<ModelId, string[]>>; status: 'ok' | 'no_candidates' | 'no_finite_suggestions';
  duration_ms: number; lexical_cache_hit: boolean }
export type Health = { status: 'ready' | 'unavailable'; models_ready: boolean; evidence_ready: boolean;
  message: string | null; model_mode?: 'demo' | 'frozen' | 'reconstructed' }
export type Models = { models: { id: ModelId; name: string; artifact_sha256: string }[]; vocabulary_size: number;
  max_distance: number; include_original: boolean; alpha: number; context_weight: number; startup_ms: number }
export type Cohort = { id: string; label: string; split: string; dataset: string; pairs: number; covered: number; coverage: number;
  models: { id: ModelId; top1_count: number; top3_count: number; top1: number; top3: number }[];
  beyond_two: number | null; out_of_vocabulary: number | null; fixes: number; regressions: number;
  top1_gain: number; top3_gain: number; exact_mcnemar_p: string | null; source: string }
export type Metrics = { dataset_id: string; vocabulary_size: number; raw_pairs: number; eligible_pairs: number;
  splits: { name: string; pairs: number; sentences: number; tokens: number }[]; validation: Cohort[]; final_test: Cohort[] }
export type Experiments = { selected_alpha: number; selected_weight: number; contextual_matched: number; contextual_available: number;
  grid: { alpha: number; weight: number; top1: number; top3: number; pairs: number }[];
  measurements: { cohort: string; stage: string; value: number; unit: string }[] }
export type EvidenceCase = { id: string; pair_id: string; cohort: string; category: string; observed: string; target: string;
  sentence: string | null; corrupted: string | null; distance: number; covered: boolean; oov: boolean; rankings: Record<string, string[]>;
  measured: string; hypothesis: string | null; candidates: [string, number][];
  score_components: Record<string, unknown>[] | Record<string, Record<string, unknown>[]> }
export type Figure = { id: string; group: string; title: string; svg: string; png: string; source: string }
export type EditStep = { operation: string; position: number; removed: string; inserted: string; before: string; after: string }
export type Explanation = { source: string; target: string; distance: number; matrix: number[][]; steps: EditStep[] | null }

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, { ...options, headers: options.body ? { 'Content-Type': 'application/json' } : undefined })
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') throw error
    throw new Error('The local API could not be reached. Check that the backend is running and try again.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok || data === null) {
    throw new Error(data?.error?.message ?? 'The local API is unavailable. Check that the backend is running and try again.')
  }
  return data as T
}

export const submit = <T>(path: string, value: object, signal?: AbortSignal) =>
  request<T>(path, { method: 'POST', body: JSON.stringify(value), signal })

export const decimal = (value: number | null | undefined, digits = 2) => value == null ? '—' : value.toFixed(digits)
export const probability = (value: number | null) => value == null ? '—' : value.toExponential(2)
export const integer = (value: number) => new Intl.NumberFormat('en-US').format(value)
export const replaceToken = (original: string, token: Token, word: string) =>
  original.slice(0, token.start) + word + original.slice(token.end)
