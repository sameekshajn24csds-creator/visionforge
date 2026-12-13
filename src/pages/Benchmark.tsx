import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Loader2, Play, RotateCcw } from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  AI_DETECTION_THRESHOLD,
  type ImageClass,
  type ModelDType,
} from '@/lib/imageClassifierConfig';
import type { BenchmarkImageScore } from '@/lib/benchmarkMetrics';

const DTYPE_OPTIONS: ModelDType[] = ['q8', 'fp32'];

// Keep this list to models with browser-compatible ONNX exports.
const MODEL_CANDIDATES = [
  {
    id: 'onnx-community/SMOGY-Ai-images-detector-ONNX',
    name: 'SMOGY',
  },
  {
    id: 'Organika/sdxl-detector',
    name: 'Organika SDXL',
  },
  {
    id: 'onnx-community/ai-source-detector-ONNX',
    name: 'AI Source Detector',
  },
  {
    id: 'onnx-community/Deep-Fake-Detector-v2-Model-ONNX',
    name: 'Deep-Fake Detector v2',
  },
] as const;

const EXCLUDED_MODELS = [
  {
    name: 'umm-maybe/AI-image-detector',
    reason: 'Hugging Face repo contains PyTorch weights, but no ONNX export.',
  },
  {
    name: 'Ateeqq/ai-vs-human-image-detector',
    reason: 'Hugging Face repo contains safetensors weights, but no ONNX export.',
  },
];

type DatasetImage = {
  name: string;
  expected: ImageClass;
  url: string;
};

type BenchmarkRow = {
  candidateId: string;
  modelId: string;
  modelName: string;
  dtype: ModelDType;
  status: 'pending' | 'loading' | 'warming' | 'running' | 'complete' | 'failed';
  device?: 'webgpu' | 'wasm';
  imageIndex?: number;
  imageCount?: number;
  accuracy?: number;
  realFalsePositives?: number;
  aiMisses?: number;
  averageSeconds?: number;
  imageScores?: BenchmarkImageScore[];
  rocAuc?: number;
  bestThreshold?: number;
  balancedAccuracyAtBestThreshold?: number;
  accuracyAtBestThreshold?: number;
  error?: string;
};

type WorkerMessage =
  | {
      type: 'progress';
      candidateId: string;
      stage: 'loading' | 'warming' | 'running';
      imageIndex?: number;
      imageCount?: number;
      device?: 'webgpu' | 'wasm';
    }
  | {
      type: 'result';
      result: Omit<BenchmarkRow, 'status'> & {
        status: 'complete' | 'failed';
      };
    };

type ImageListResponse = {
  real: Array<{ name: string; url: string }>;
  ai: Array<{ name: string; url: string }>;
};

const BENCHMARK_IMAGES_PER_CLASS = 10;
const BENCHMARK_SESSION_KEY = 'visionforge.benchmark-run-v2';

type SavedBenchmarkRun = {
  datasetKey: string;
  rows: BenchmarkRow[];
};

function createCandidateId(id: string, dtype: ModelDType): string {
  return `${id}:${dtype}`;
}

function getInitialRows(): BenchmarkRow[] {
  return MODEL_CANDIDATES.flatMap((candidate) =>
    DTYPE_OPTIONS.map((dtype) => ({
      candidateId: createCandidateId(candidate.id, dtype),
      modelId: candidate.id,
      modelName: candidate.name,
      dtype,
      status: 'pending',
    })),
  );
}

function getDatasetKey(images: DatasetImage[]): string {
  return images
    .map(({ expected, url }) => `${expected}:${url}`)
    .sort()
    .join('|');
}

function isBenchmarkImageScore(value: unknown): value is BenchmarkImageScore {
  if (!value || typeof value !== 'object') return false;
  const score = value as Partial<BenchmarkImageScore>;
  return (
    typeof score.imageName === 'string' &&
    (score.expected === 'ai' || score.expected === 'real') &&
    typeof score.aiScore === 'number' &&
    Number.isFinite(score.aiScore) &&
    score.aiScore >= 0 &&
    score.aiScore <= 1
  );
}

function isBenchmarkRow(value: unknown): value is BenchmarkRow {
  if (!value || typeof value !== 'object') return false;
  const row = value as Partial<BenchmarkRow>;
  const validStatus =
    typeof row.candidateId === 'string' &&
    typeof row.modelId === 'string' &&
    typeof row.modelName === 'string' &&
    (row.dtype === 'q8' || row.dtype === 'fp32') &&
    ['pending', 'loading', 'warming', 'running', 'complete', 'failed'].includes(row.status ?? '');
  if (!validStatus || row.status !== 'complete') return validStatus;

  return (
    Number.isFinite(row.accuracy) &&
    Number.isFinite(row.realFalsePositives) &&
    Number.isFinite(row.aiMisses) &&
    Number.isFinite(row.averageSeconds) &&
    Number.isFinite(row.rocAuc) &&
    Number.isFinite(row.bestThreshold) &&
    Number.isFinite(row.balancedAccuracyAtBestThreshold) &&
    Number.isFinite(row.accuracyAtBestThreshold) &&
    Array.isArray(row.imageScores) &&
    row.imageScores.every(isBenchmarkImageScore)
  );
}

function readSavedRows(datasetKey: string, imageCount: number): BenchmarkRow[] | null {
  try {
    const stored = window.sessionStorage.getItem(BENCHMARK_SESSION_KEY);
    if (!stored) return null;

    const parsed: unknown = JSON.parse(stored);
    if (!parsed || typeof parsed !== 'object') return null;
    const savedRun = parsed as Partial<SavedBenchmarkRun>;
    if (
      savedRun.datasetKey !== datasetKey ||
      !Array.isArray(savedRun.rows) ||
      !savedRun.rows.every(isBenchmarkRow)
    ) {
      return null;
    }

    const templates = getInitialRows();
    if (savedRun.rows.length !== templates.length) return null;

    return templates.map((template) => {
      const savedRow = savedRun.rows?.find(({ candidateId }) => candidateId === template.candidateId);
      if (!savedRow) return template;

      const completedStatus =
        savedRow.status === 'complete' &&
        savedRow.imageScores?.length === imageCount;
      const failedStatus = savedRow.status === 'failed';
      return {
        ...template,
        ...savedRow,
        status: completedStatus || failedStatus ? savedRow.status : 'pending',
        imageIndex: undefined,
        imageCount: undefined,
      };
    });
  } catch (error) {
    console.warn('Could not restore the previous benchmark progress.', error);
    return null;
  }
}

function compareModelRows(left: BenchmarkRow, right: BenchmarkRow): number {
  return (
    (right.rocAuc ?? -1) - (left.rocAuc ?? -1) ||
    (right.balancedAccuracyAtBestThreshold ?? -1) - (left.balancedAccuracyAtBestThreshold ?? -1) ||
    (right.accuracyAtBestThreshold ?? -1) - (left.accuracyAtBestThreshold ?? -1) ||
    (left.averageSeconds ?? Infinity) - (right.averageSeconds ?? Infinity)
  );
}

function getTopModelRows(rows: BenchmarkRow[]): BenchmarkRow[] {
  const bestByModel = new Map<string, BenchmarkRow>();
  for (const row of rows) {
    if (row.status !== 'complete' || row.rocAuc === undefined || !row.imageScores) continue;
    const current = bestByModel.get(row.modelId);
    if (!current || compareModelRows(row, current) < 0) bestByModel.set(row.modelId, row);
  }
  return [...bestByModel.values()].sort(compareModelRows).slice(0, 2);
}

export default function Benchmark() {
  const [images, setImages] = useState<DatasetImage[]>([]);
  const [rows, setRows] = useState<BenchmarkRow[]>(getInitialRows);
  const [isLoadingImages, setIsLoadingImages] = useState(true);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeCandidate, setActiveCandidate] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);

  const imageCounts = useMemo(
    () => ({
      real: images.filter(({ expected }) => expected === 'real').length,
      ai: images.filter(({ expected }) => expected === 'ai').length,
    }),
    [images],
  );

  const loadImages = useCallback(async () => {
    setIsLoadingImages(true);
    setError(null);
    try {
      const response = await fetch('/__benchmark/images');
      if (!response.ok) throw new Error(`Image list request failed with HTTP ${response.status}.`);
      const listedImages = await response.json() as ImageListResponse;
      const dataset = [
        ...listedImages.real.map(({ name, url }) => ({ name, url, expected: 'real' as const })),
        ...listedImages.ai.map(({ name, url }) => ({ name, url, expected: 'ai' as const })),
      ];
      setImages(dataset);
      setRows(readSavedRows(getDatasetKey(dataset), dataset.length) ?? getInitialRows());
    } catch (loadError) {
      const message = loadError instanceof Error ? loadError.message : String(loadError);
      setError(message);
    } finally {
      setIsLoadingImages(false);
    }
  }, []);

  useEffect(() => {
    void loadImages();
  }, [loadImages]);

  useEffect(() => () => workerRef.current?.terminate(), []);

  useEffect(() => {
    if (images.length === 0) return;
    try {
      window.sessionStorage.setItem(
        BENCHMARK_SESSION_KEY,
        JSON.stringify({ datasetKey: getDatasetKey(images), rows } satisfies SavedBenchmarkRun),
      );
    } catch (saveError) {
      console.warn('Could not save benchmark progress in this browser session.', saveError);
    }
  }, [images, rows]);

  const handleWorkerMessage = useCallback((event: MessageEvent<WorkerMessage>) => {
    const message = event.data;
    if (message.type === 'progress') {
      setActiveCandidate(message.candidateId);
      setRows((currentRows) =>
        currentRows.map((row) =>
          row.candidateId === message.candidateId
            ? {
                ...row,
                status: message.stage,
                imageIndex: message.imageIndex,
                imageCount: message.imageCount,
                device: message.device,
              }
            : row,
        ),
      );
      return;
    }

    setRows((currentRows) =>
      currentRows.map((row) =>
        row.candidateId === message.result.candidateId
          ? { ...row, ...message.result }
          : row,
      ),
    );

    if (message.result.status === 'failed') {
      console.error(`${message.result.modelName} (${message.result.dtype}) failed:`, message.result.error);
    }
  }, []);

  const handleWorkerError = useCallback((event: ErrorEvent) => {
    setError(event.message || 'The benchmark worker failed unexpectedly.');
    setIsRunning(false);
    setActiveCandidate(null);
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const runBenchmark = () => {
    if (isRunning || imageCounts.real < BENCHMARK_IMAGES_PER_CLASS || imageCounts.ai < BENCHMARK_IMAGES_PER_CLASS) {
      return;
    }

    const allCandidates = MODEL_CANDIDATES.flatMap((candidate) =>
      DTYPE_OPTIONS.map((dtype) => ({
        ...candidate,
        dtype,
      })),
    );
    const pendingCandidateIds = new Set(
      rows.filter(({ status }) => status === 'pending').map(({ candidateId }) => candidateId),
    );
    const restartCompletedRun = pendingCandidateIds.size === 0;
    const candidates = restartCompletedRun
      ? allCandidates
      : allCandidates.filter(({ id, dtype }) => pendingCandidateIds.has(createCandidateId(id, dtype)));

    setError(null);
    if (restartCompletedRun) setRows(getInitialRows());
    setIsRunning(true);
    setActiveCandidate(null);

    const worker = new Worker(
      new URL('../workers/imageBenchmark.worker.ts', import.meta.url),
      { type: 'module' },
    );
    workerRef.current = worker;
    worker.addEventListener('message', handleWorkerMessage);
    worker.addEventListener('error', handleWorkerError);

    worker.postMessage({ type: 'run', candidates, images });
  };

  const allRowsComplete =
    rows.length > 0 &&
    rows.every(({ status }) => status === 'complete' || status === 'failed');

  useEffect(() => {
    if (!isRunning || !allRowsComplete) return;

    setIsRunning(false);
    setActiveCandidate(null);
    workerRef.current?.terminate();
    workerRef.current = null;
  }, [allRowsComplete, isRunning]);

  const canRun =
    !isLoadingImages &&
    !isRunning &&
    imageCounts.real >= BENCHMARK_IMAGES_PER_CLASS &&
    imageCounts.ai >= BENCHMARK_IMAGES_PER_CLASS;

  const currentRow = rows.find(({ candidateId }) => candidateId === activeCandidate);
  const topModelRows = useMemo(() => getTopModelRows(rows), [rows]);

  return (
    <main className="min-h-screen bg-background px-4 py-10 text-foreground sm:px-8">
      <div className="mx-auto max-w-7xl space-y-8">
        <Link to="/" className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-primary">
          <ArrowLeft className="h-4 w-4" />
          Back to analyzer
        </Link>

        <header className="space-y-3">
          <p className="text-sm font-semibold uppercase tracking-[0.2em] text-primary">Developer tool</p>
          <h1 className="text-3xl font-bold sm:text-4xl">Image detector benchmark</h1>
          <p className="max-w-3xl text-muted-foreground">
            Compare compatible ONNX image detectors and both q8 and fp32 weights against your local labeled images.
            Inference timings exclude model downloads and a warm-up pass.
          </p>
        </header>

        <section className="glass-card space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-semibold">Test set</h2>
              <p className="text-sm text-muted-foreground">
                {isLoadingImages
                  ? 'Finding images in public/test-images/...'
                  : `${imageCounts.real} real · ${imageCounts.ai} AI`}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void loadImages()}
              disabled={isLoadingImages || isRunning}
              className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50"
            >
              <RotateCcw className="h-4 w-4" />
              Rescan folders
            </button>
          </div>
          <p className="text-sm text-muted-foreground">
            Put at least {BENCHMARK_IMAGES_PER_CLASS} supported image files in each of
            {' '}<code>public/test-images/real/</code> and <code>public/test-images/ai/</code>.
          </p>
          {images.length > 0 && (
            <details className="text-sm">
              <summary className="cursor-pointer text-primary">Show detected filenames</summary>
              <ul className="mt-2 grid gap-1 text-muted-foreground sm:grid-cols-2">
                {images.map((image) => (
                  <li key={`${image.expected}:${image.name}`}>
                    {image.expected.toUpperCase()}: {image.name}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </section>

        <section className="glass-card space-y-4 overflow-hidden p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-lg font-semibold">Model results</h2>
              <p className="text-sm text-muted-foreground">
                AI verdict threshold: {(AI_DETECTION_THRESHOLD * 100).toFixed(0)}%. Lower inference time is better.
              </p>
            </div>
            <button
              type="button"
              onClick={runBenchmark}
              disabled={!canRun}
              className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2 font-semibold text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {isRunning ? 'Benchmarking…' : 'Run benchmark'}
            </button>
          </div>

          {isRunning && currentRow && (
            <p className="text-sm text-primary" aria-live="polite">
              {currentRow.status === 'loading' && `Loading ${currentRow.modelName} (${currentRow.dtype})…`}
              {currentRow.status === 'warming' && `Warming ${currentRow.modelName}…`}
              {currentRow.status === 'running' &&
                `Testing ${currentRow.modelName} (${currentRow.dtype}) · image ${currentRow.imageIndex} of ${currentRow.imageCount} · ${currentRow.device?.toUpperCase()}`}
            </p>
          )}

          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}

          <div className="overflow-x-auto">
            <table className="w-full min-w-[1450px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-border text-muted-foreground">
                  <th className="px-3 py-3 font-medium">Model</th>
                  <th className="px-3 py-3 font-medium">Dtype</th>
                  <th className="px-3 py-3 font-medium">
                    Accuracy @ {AI_DETECTION_THRESHOLD.toFixed(1)}
                  </th>
                  <th className="px-3 py-3 font-medium">Real → AI</th>
                  <th className="px-3 py-3 font-medium">AI missed</th>
                  <th className="px-3 py-3 font-medium">ROC AUC</th>
                  <th className="px-3 py-3 font-medium">Best threshold</th>
                  <th className="px-3 py-3 font-medium">Accuracy @ best</th>
                  <th className="px-3 py-3 font-medium">Avg seconds / image</th>
                  <th className="px-3 py-3 font-medium">Runtime / status</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.candidateId} className="border-b border-border/60 align-top">
                    <td className="px-3 py-3">
                      <span className="font-medium">{row.modelName}</span>
                      <span className="mt-1 block max-w-xs break-all text-xs text-muted-foreground">{row.modelId}</span>
                    </td>
                    <td className="px-3 py-3 uppercase">{row.dtype}</td>
                    <td className="px-3 py-3">
                      {row.accuracy === undefined ? '—' : `${(row.accuracy * 100).toFixed(1)}%`}
                    </td>
                    <td className="px-3 py-3">{row.realFalsePositives ?? '—'}</td>
                    <td className="px-3 py-3">{row.aiMisses ?? '—'}</td>
                    <td className="px-3 py-3">{row.rocAuc?.toFixed(3) ?? '—'}</td>
                    <td className="px-3 py-3">
                      {row.bestThreshold === undefined
                        ? '—'
                        : row.bestThreshold > 1
                          ? '>1'
                          : row.bestThreshold.toFixed(3)}
                    </td>
                    <td className="px-3 py-3">
                      {row.accuracyAtBestThreshold === undefined
                        ? '—'
                        : `${(row.accuracyAtBestThreshold * 100).toFixed(1)}%`}
                    </td>
                    <td className="px-3 py-3">{row.averageSeconds?.toFixed(3) ?? '—'}</td>
                    <td className="max-w-sm px-3 py-3">
                      <span>
                        {row.device ? `${row.device.toUpperCase()} · ` : ''}
                        {row.status}
                      </span>
                      {row.error && <p className="mt-1 break-words text-xs text-destructive">{row.error}</p>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">
            The best threshold maximizes balanced accuracy on this test set; accuracy at that threshold is reported
            separately. These are in-sample results, not held-out validation. Average time excludes downloads and warm-up.
          </p>
        </section>

        {topModelRows.length > 0 && (
          <section className="glass-card space-y-4 p-5">
            <div>
              <h2 className="text-lg font-semibold">Per-image AI scores</h2>
              <p className="text-sm text-muted-foreground">
                Top distinct models ranked by ROC AUC; each uses its best dtype. Scores are the raw AI-class probabilities.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="px-3 py-2 font-medium">Image</th>
                    <th className="px-3 py-2 font-medium">Label</th>
                    {topModelRows.map((row) => (
                      <th key={row.candidateId} className="px-3 py-2 font-medium">
                        {row.modelName} ({row.dtype.toUpperCase()})
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {images.map((image) => (
                    <tr key={`${image.expected}:${image.name}`} className="border-b border-border/60">
                      <td className="px-3 py-2">{image.name}</td>
                      <td className="px-3 py-2 uppercase">{image.expected}</td>
                      {topModelRows.map((row) => {
                        const score = row.imageScores?.find(
                          ({ imageName, expected }) =>
                            imageName === image.name && expected === image.expected,
                        );
                        return (
                          <td key={row.candidateId} className="px-3 py-2 tabular-nums">
                            {score ? score.aiScore.toFixed(4) : '—'}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        <section className="glass-card space-y-3 p-5">
          <h2 className="text-lg font-semibold">Candidates not included</h2>
          <ul className="space-y-2 text-sm text-muted-foreground">
            {EXCLUDED_MODELS.map(({ name, reason }) => (
              <li key={name}>
                <span className="font-medium text-foreground">{name}</span>
                {' — '}
                {reason}
              </li>
            ))}
          </ul>
        </section>

        <p className="text-xs text-muted-foreground">
          Benchmark results are for comparison only and do not change the analyzer&apos;s selected model or threshold.
        </p>
      </div>
    </main>
  );
}
