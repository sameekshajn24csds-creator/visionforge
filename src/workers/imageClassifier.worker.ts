import type { ImageClassificationPipeline } from '@huggingface/transformers';
import {
  IMAGE_MODEL_DTYPE,
  IMAGE_MODEL_ID,
  mapModelLabelToClass,
  type ModelDevice,
} from '@/lib/imageClassifierConfig';
const WARMUP_IMAGE_SIZE = 224;

type RawClassification = {
  label: string;
  score: number;
};

type ModelRuntimeInfo = {
  modelId: string;
  configNameOrPath: string | null;
  dtype: typeof IMAGE_MODEL_DTYPE;
  device: ModelDevice;
  id2label: Record<string, string>;
};

type LoadedModel = ModelRuntimeInfo & {
  classifier: ImageClassificationPipeline;
};

type WorkerRequest =
  | { id: number; type: 'preload' }
  | { id: number; type: 'classify'; image: Blob };

type WorkerResponse =
  | { id: number; success: true; result?: ModelRuntimeInfo; predictions?: RawClassification[] }
  | { id: number; success: false; error: string };

type WorkerScope = typeof globalThis & {
  addEventListener(
    type: 'message',
    listener: (event: MessageEvent<WorkerRequest>) => void,
  ): void;
  postMessage(message: WorkerResponse): void;
};

type NavigatorWithWebGPU = Navigator & {
  gpu?: {
    requestAdapter: () => Promise<unknown>;
  };
};

const workerScope = globalThis as WorkerScope;
let loadedModelPromise: Promise<LoadedModel> | null = null;
let wasmFallbackPromise: Promise<LoadedModel> | null = null;

async function loadAndWarmModel(device: ModelDevice): Promise<LoadedModel> {
  const { pipeline } = await import('@huggingface/transformers');
  const classifier = await pipeline('image-classification', IMAGE_MODEL_ID, {
    dtype: IMAGE_MODEL_DTYPE,
    device,
  });

  const modelConfig = classifier.model.config as typeof classifier.model.config & {
    _name_or_path?: string;
    id2label?: Record<string, string>;
  };
  const id2label = modelConfig.id2label;
  if (!id2label) throw new Error('The loaded image model has no id2label configuration.');
  const mappedClasses = Object.values(id2label).map(mapModelLabelToClass);
  if (!mappedClasses.includes('ai') || !mappedClasses.includes('real')) {
    throw new Error(`The loaded model has unsupported labels: ${JSON.stringify(id2label)}`);
  }

  const warmupCanvas = new OffscreenCanvas(WARMUP_IMAGE_SIZE, WARMUP_IMAGE_SIZE);
  const context = warmupCanvas.getContext('2d');
  if (!context) throw new Error('Could not create the model warm-up image.');
  context.fillStyle = '#808080';
  context.fillRect(0, 0, WARMUP_IMAGE_SIZE, WARMUP_IMAGE_SIZE);
  await classifier(warmupCanvas, { top_k: 1 });

  return {
    classifier,
    modelId: IMAGE_MODEL_ID,
    configNameOrPath: modelConfig._name_or_path ?? null,
    dtype: IMAGE_MODEL_DTYPE,
    device,
    id2label,
  };
}

async function initializeModel(): Promise<LoadedModel> {
  const gpu = (navigator as NavigatorWithWebGPU).gpu;
  let hasWebGPU = false;

  if (gpu) {
    try {
      hasWebGPU = Boolean(await gpu.requestAdapter());
    } catch (error) {
      console.warn('Could not initialize WebGPU; using WASM.', error);
    }
  }

  if (hasWebGPU) {
    try {
      return await loadAndWarmModel('webgpu');
    } catch (error) {
      console.warn('WebGPU model initialization failed; falling back to WASM.', error);
    }
  }

  return loadAndWarmModel('wasm');
}

function getLoadedModel(): Promise<LoadedModel> {
  if (!loadedModelPromise) {
    loadedModelPromise = initializeModel().catch((error: unknown) => {
      loadedModelPromise = null;
      throw error;
    });
  }
  return loadedModelPromise;
}

function getWasmFallback(): Promise<LoadedModel> {
  if (!wasmFallbackPromise) {
    wasmFallbackPromise = loadAndWarmModel('wasm').catch((error: unknown) => {
      wasmFallbackPromise = null;
      throw error;
    });
  }
  return wasmFallbackPromise;
}

async function classify(
  image: Blob,
): Promise<{ model: ModelRuntimeInfo; predictions: RawClassification[] }> {
  const loadedModel = await getLoadedModel();

  try {
    const predictions = await loadedModel.classifier(image, { top_k: null });
    const { classifier: _classifier, ...model } = loadedModel;
    return { model, predictions };
  } catch (error) {
    if (loadedModel.device === 'wasm') throw error;

    console.warn('WebGPU inference failed; retrying with WASM.', error);
    const fallbackModel = await getWasmFallback();
    loadedModelPromise = Promise.resolve(fallbackModel);
    const predictions = await fallbackModel.classifier(image, { top_k: null });
    const { classifier: _classifier, ...model } = fallbackModel;
    return { model, predictions };
  }
}

workerScope.addEventListener('message', async (event) => {
  const { id } = event.data;

  try {
    if (event.data.type === 'preload') {
      const { classifier: _classifier, ...result } = await getLoadedModel();
      workerScope.postMessage({ id, success: true, result });
      return;
    }

    const { model, predictions } = await classify(event.data.image);
    workerScope.postMessage({ id, success: true, result: model, predictions });
  } catch (error) {
    workerScope.postMessage({
      id,
      success: false,
      error: error instanceof Error ? error.message : String(error),
    });
  }
});
