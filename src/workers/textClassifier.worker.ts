import type { TextClassificationPipeline } from '@huggingface/transformers';
import { TEXT_CLASSIFIER_MODEL_IDS } from '@/lib/textClassifierConfig';
import { loadWithBrowserCacheFallback } from '@/lib/transformersCache';

const TEXT_CLASSIFIER_DTYPE = 'q8';

type TextPrediction = {
  label: string;
  score: number;
};

type ModelConfig = {
  id2label?: Record<string, string>;
};

type LoadedClassifier = {
  pipeline: TextClassificationPipeline;
  device: 'webgpu' | 'wasm';
  modelId: string;
};

type TextClassificationResult = {
  modelId: string;
  device: 'webgpu' | 'wasm';
  aiScore: number;
};

type WorkerRequest = {
  id: number;
  text: string;
};

type WorkerResponse =
  | {
      id: number;
      success: true;
      result: TextClassificationResult;
    }
  | { id: number; success: false; error: string };

type WorkerScope = typeof globalThis & {
  addEventListener(type: 'message', listener: (event: MessageEvent<WorkerRequest>) => void): void;
  postMessage(message: WorkerResponse): void;
};

type NavigatorWithWebGPU = Navigator & {
  gpu?: { requestAdapter: () => Promise<unknown> };
};

const workerScope = globalThis as WorkerScope;
let classifierPromise: Promise<LoadedClassifier> | null = null;
let classifierKey: string | null = null;
let selectedModelId: string | null = null;
const unavailableModelIds = new Set<string>();
const unavailableModelErrors = new Map<string, string>();

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function textClassFromLabel(label: string): 'ai' | 'human' | null {
  const normalized = label.trim().toLowerCase().replace(/[_-]+/g, ' ');
  const isAi = /\b(ai|artificial|fake|generated|machine|chatgpt|gpt|synthetic)\b/.test(normalized);
  const isHuman = /\b(human|real|original|authentic|written by human)\b/.test(normalized);
  if (isAi === isHuman) return null;
  return isAi ? 'ai' : 'human';
}

function getClassForPrediction(label: string, id2label: Record<string, string>): 'ai' | 'human' | null {
  const directMatch = textClassFromLabel(label);
  if (directMatch) return directMatch;

  const labelIndex = /^label[_\s-]?(\d+)$/i.exec(label)?.[1];
  return labelIndex ? textClassFromLabel(id2label[labelIndex] ?? '') : null;
}

async function loadClassifier(
  device: 'webgpu' | 'wasm',
  modelId: string,
): Promise<LoadedClassifier> {
  const { env, pipeline } = await import('@huggingface/transformers');
  const classifier = await loadWithBrowserCacheFallback(env, () =>
    pipeline('text-classification', modelId, {
      dtype: TEXT_CLASSIFIER_DTYPE,
      device,
    }),
  );

  return { pipeline: classifier, device, modelId };
}

function getLoadedClassifier(
  device: 'webgpu' | 'wasm',
  modelId: string,
): Promise<LoadedClassifier> {
  const key = `${modelId}:${device}`;
  if (!classifierPromise || classifierKey !== key) {
    classifierKey = key;
    classifierPromise = loadClassifier(device, modelId).catch((error: unknown) => {
      if (classifierKey === key) {
        classifierPromise = null;
        classifierKey = null;
      }
      throw error;
    });
  }
  return classifierPromise;
}

function resetLoadedClassifier(): void {
  classifierPromise = null;
  classifierKey = null;
}

async function classifyWithDevice(
  text: string,
  modelId: string,
  device: 'webgpu' | 'wasm',
): Promise<TextClassificationResult> {
  const loaded = await getLoadedClassifier(device, modelId);
  const config = loaded.pipeline.model.config as ModelConfig;
  const id2label = config.id2label ?? {};
  const predictions = await loaded.pipeline(text, { top_k: null }) as TextPrediction[];
  let aiScore = 0;
  let humanScore = 0;

  for (const prediction of predictions) {
    if (!Number.isFinite(prediction.score) || prediction.score < 0 || prediction.score > 1) {
      throw new Error('The text model returned an invalid classification score.');
    }
    const classification = getClassForPrediction(prediction.label, id2label);
    if (classification === 'ai') aiScore += prediction.score;
    if (classification === 'human') humanScore += prediction.score;
  }

  if (aiScore === 0 && humanScore === 0) {
    throw new Error(`The text model returned unsupported labels: ${predictions.map(({ label }) => label).join(', ')}`);
  }
  const normalizedTotal = aiScore + humanScore;
  if (normalizedTotal > 1.0001) {
    throw new Error('The text model returned invalid class probabilities.');
  }

  return {
    modelId: loaded.modelId,
    device: loaded.device,
    aiScore: aiScore / normalizedTotal,
  };
}

async function classifyWithFirstAvailableModel(
  text: string,
  hasWebGPU: boolean,
): Promise<TextClassificationResult> {
  const modelIds = selectedModelId
    ? [selectedModelId, ...TEXT_CLASSIFIER_MODEL_IDS.filter((modelId) => modelId !== selectedModelId)]
    : TEXT_CLASSIFIER_MODEL_IDS;
  const modelFailures: string[] = [];

  for (const modelId of modelIds) {
    if (unavailableModelIds.has(modelId)) {
      modelFailures.push(`${modelId} (previously unavailable: ${unavailableModelErrors.get(modelId) ?? 'unknown error'})`);
      continue;
    }
    const deviceFailures: string[] = [];

    if (hasWebGPU) {
      try {
        const result = await classifyWithDevice(text, modelId, 'webgpu');
        selectedModelId = modelId;
        return result;
      } catch (error) {
        deviceFailures.push(`WebGPU: ${getErrorMessage(error)}`);
        resetLoadedClassifier();
        console.warn(`${modelId} failed on WebGPU; trying WASM.`, error);
      }
    }

    try {
      const result = await classifyWithDevice(text, modelId, 'wasm');
      selectedModelId = modelId;
      return result;
    } catch (error) {
      deviceFailures.push(`WASM: ${getErrorMessage(error)}`);
      resetLoadedClassifier();
      unavailableModelIds.add(modelId);
      const failureMessage = deviceFailures.join('; ');
      unavailableModelErrors.set(modelId, failureMessage);
      modelFailures.push(`${modelId} (${failureMessage})`);
      console.warn(`${modelId} could not be loaded or classified.`, error);
    }
  }

  throw new Error(`No ONNX text classifier loaded successfully. ${modelFailures.join(' | ')}`);
}

workerScope.addEventListener('message', async (event) => {
  const { id, text } = event.data;

  try {
    const gpu = (navigator as NavigatorWithWebGPU).gpu;
    let hasWebGPU = false;
    if (gpu) {
      try {
        hasWebGPU = Boolean(await gpu.requestAdapter());
      } catch (error) {
        console.warn('Could not initialize WebGPU for text detection; using WASM.', error);
      }
    }

    workerScope.postMessage({
      id,
      success: true,
      result: await classifyWithFirstAvailableModel(text, hasWebGPU),
    });
  } catch (error) {
    workerScope.postMessage({ id, success: false, error: getErrorMessage(error) });
  }
});
