import type { ImageClassificationPipeline } from '@huggingface/transformers';
import { AI_DETECTION_THRESHOLD, mapModelLabelToClass, type ImageClass, type ModelDType } from '@/lib/imageClassifierConfig';
import { calculateBenchmarkMetrics, type BenchmarkImageScore } from '@/lib/benchmarkMetrics';
import { loadWithBrowserCacheFallback } from '@/lib/transformersCache';

type BenchmarkCandidate = {
  id: string;
  name: string;
  dtype: ModelDType;
};

type BenchmarkImage = {
  name: string;
  expected: ImageClass;
  url: string;
};

type BenchmarkResult = {
  candidateId: string;
  modelId: string;
  modelName: string;
  dtype: ModelDType;
  status: 'complete' | 'failed';
  device?: 'webgpu' | 'wasm';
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

type BenchmarkRequest = {
  type: 'run';
  candidates: BenchmarkCandidate[];
  images: BenchmarkImage[];
};

type BenchmarkUpdate =
  | {
      type: 'progress';
      candidateId: string;
      modelName: string;
      dtype: ModelDType;
      stage: 'loading' | 'warming' | 'running';
      imageIndex?: number;
      imageCount?: number;
      device?: 'webgpu' | 'wasm';
    }
  | { type: 'result'; result: BenchmarkResult };

type BenchmarkWorkerScope = typeof globalThis & {
  addEventListener(type: 'message', listener: (event: MessageEvent<BenchmarkRequest>) => void): void;
  postMessage(message: BenchmarkUpdate): void;
};

type RawClassification = { label: string; score: number };
type ModelConfig = { id2label?: Record<string, string> };
type NavigatorWithWebGPU = Navigator & {
  gpu?: { requestAdapter: () => Promise<unknown> };
};

const workerScope = globalThis as BenchmarkWorkerScope;

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function getClassScore(predictions: RawClassification[], imageClass: ImageClass): number {
  return predictions.reduce(
    (total, prediction) =>
      mapModelLabelToClass(prediction.label) === imageClass ? total + prediction.score : total,
    0,
  );
}

async function loadClassifier(
  candidate: BenchmarkCandidate,
  device: 'webgpu' | 'wasm',
): Promise<ImageClassificationPipeline> {
  const { env, pipeline } = await import('@huggingface/transformers');
  const classifier = await loadWithBrowserCacheFallback(env, () =>
    pipeline('image-classification', candidate.id, {
      dtype: candidate.dtype,
      device,
    }),
  );
  const config = classifier.model.config as ModelConfig;
  const mappedClasses = Object.values(config.id2label ?? {}).map(mapModelLabelToClass);
  if (!mappedClasses.includes('ai') || !mappedClasses.includes('real')) {
    throw new Error(`Unsupported model labels: ${JSON.stringify(config.id2label ?? {})}`);
  }
  return classifier;
}

function warmupImage(): OffscreenCanvas {
  const canvas = new OffscreenCanvas(224, 224);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not create the model warm-up image.');
  context.fillStyle = '#808080';
  context.fillRect(0, 0, canvas.width, canvas.height);
  return canvas;
}

async function runCandidate(
  candidate: BenchmarkCandidate,
  images: BenchmarkImage[],
  requestedDevice: 'webgpu' | 'wasm',
): Promise<BenchmarkResult> {
  const candidateId = `${candidate.id}:${candidate.dtype}`;
  const evaluate = async (activeDevice: 'webgpu' | 'wasm'): Promise<BenchmarkResult> => {
    let classifier: ImageClassificationPipeline | null = null;
    const reportProgress = (stage: 'loading' | 'warming' | 'running', imageIndex?: number) => {
      workerScope.postMessage({
        type: 'progress',
        candidateId,
        modelName: candidate.name,
        dtype: candidate.dtype,
        stage,
        imageIndex,
        imageCount: images.length,
        device: activeDevice,
      });
    };

    reportProgress('loading');
    classifier = await loadClassifier(candidate, activeDevice);
    reportProgress('warming');
    await classifier(warmupImage(), { top_k: null });

    let correct = 0;
    let realFalsePositives = 0;
    let aiMisses = 0;
    let inferenceMilliseconds = 0;
    const imageScores: BenchmarkImageScore[] = [];

    for (const [index, image] of images.entries()) {
      reportProgress('running', index + 1);
      const response = await fetch(image.url);
      if (!response.ok) throw new Error(`Could not load ${image.name}: HTTP ${response.status}`);
      const blob = await response.blob();
      const startedAt = performance.now();
      const predictions = await classifier(blob, { top_k: null });
      inferenceMilliseconds += performance.now() - startedAt;

      const aiScore = getClassScore(predictions, 'ai');
      imageScores.push({ imageName: image.name, expected: image.expected, aiScore });
      const predictedAsAi = aiScore >= AI_DETECTION_THRESHOLD;
      const isCorrect = predictedAsAi === (image.expected === 'ai');
      if (isCorrect) correct += 1;
      if (image.expected === 'real' && predictedAsAi) realFalsePositives += 1;
      if (image.expected === 'ai' && !predictedAsAi) aiMisses += 1;
    }

    const metrics = calculateBenchmarkMetrics(imageScores);
    classifier = null;
    return {
      candidateId,
      modelId: candidate.id,
      modelName: candidate.name,
      dtype: candidate.dtype,
      status: 'complete',
      device: activeDevice,
      accuracy: correct / images.length,
      realFalsePositives,
      aiMisses,
      averageSeconds: inferenceMilliseconds / images.length / 1000,
      imageScores,
      ...metrics,
    };
  };

  try {
    return await evaluate(requestedDevice);
  } catch (error) {
    if (requestedDevice !== 'webgpu') throw error;
    console.warn(`${candidate.name} could not complete its WebGPU benchmark; retrying with WASM.`, error);
    return evaluate('wasm');
  }
}

workerScope.addEventListener('message', async (event) => {
  const { candidates, images } = event.data;
  const gpu = (navigator as NavigatorWithWebGPU).gpu;
  let hasWebGPU = false;
  if (gpu) {
    try {
      hasWebGPU = Boolean(await gpu.requestAdapter());
    } catch (error) {
      console.warn('Could not initialize WebGPU for benchmarking; using WASM.', error);
    }
  }

  for (const candidate of candidates) {
    try {
      const result = await runCandidate(candidate, images, hasWebGPU ? 'webgpu' : 'wasm');
      workerScope.postMessage({ type: 'result', result });
    } catch (error) {
      workerScope.postMessage({
        type: 'result',
        result: {
          candidateId: `${candidate.id}:${candidate.dtype}`,
          modelId: candidate.id,
          modelName: candidate.name,
          dtype: candidate.dtype,
          status: 'failed',
          error: getErrorMessage(error),
        },
      });
    }
  }
});
