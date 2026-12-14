import type { ImageClassificationPipeline } from '@huggingface/transformers';
import {
  DEFAULT_IMAGE_MODELS,
  mapModelLabelToClass,
  type ImageModelDefinition,
  type ModelDevice,
  type ModelDType,
} from '@/lib/imageClassifierConfig';
import { loadWithBrowserCacheFallback } from '@/lib/transformersCache';

const WARMUP_IMAGE_SIZE = 224;

type RawClassification = {
  label: string;
  score: number;
};

type ModelRuntimeInfo = {
  modelId: string;
  name: string;
  configNameOrPath: string | null;
  dtype: ModelDType;
  device: ModelDevice;
  id2label: Record<string, string>;
};

type ModelClassification = ModelRuntimeInfo & {
  predictions: RawClassification[];
};

type ModelFailure = {
  modelId: string;
  name: string;
  error: string;
};

type LoadedModel = ModelRuntimeInfo & {
  definition: ImageModelDefinition;
  classifier: ImageClassificationPipeline;
};

type LoadedModels = {
  models: LoadedModel[];
  failures: ModelFailure[];
};

type WorkerRequest =
  | { id: number; type: 'preload'; models: ImageModelDefinition[] }
  | { id: number; type: 'classify'; image: Blob };

type WorkerResponse =
  | {
      id: number;
      success: true;
      models?: ModelRuntimeInfo[];
      predictions?: ModelClassification[];
      failures?: ModelFailure[];
    }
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
let loadedModelsPromise: Promise<LoadedModels> | null = null;

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function loadAndWarmModel(
  definition: ImageModelDefinition,
  device: ModelDevice,
): Promise<LoadedModel> {
  const { env, pipeline } = await import('@huggingface/transformers');
  const classifier = await loadWithBrowserCacheFallback(env, () =>
    pipeline('image-classification', definition.id, {
      dtype: definition.dtype,
      device,
    }),
  );

  const modelConfig = classifier.model.config as typeof classifier.model.config & {
    _name_or_path?: string;
    id2label?: Record<string, string>;
  };
  const id2label = modelConfig.id2label;
  if (!id2label) throw new Error('The model has no id2label configuration.');
  const mappedClasses = Object.values(id2label).map(mapModelLabelToClass);
  if (!mappedClasses.includes('ai') || !mappedClasses.includes('real')) {
    throw new Error(`The model has unsupported labels: ${JSON.stringify(id2label)}`);
  }

  const warmupCanvas = new OffscreenCanvas(WARMUP_IMAGE_SIZE, WARMUP_IMAGE_SIZE);
  const context = warmupCanvas.getContext('2d');
  if (!context) throw new Error('Could not create the model warm-up image.');
  context.fillStyle = '#808080';
  context.fillRect(0, 0, WARMUP_IMAGE_SIZE, WARMUP_IMAGE_SIZE);
  await classifier(warmupCanvas, { top_k: 1 });

  return {
    classifier,
    definition,
    modelId: definition.id,
    name: definition.name,
    configNameOrPath: modelConfig._name_or_path ?? null,
    dtype: definition.dtype,
    device,
    id2label,
  };
}

async function loadModel(
  definition: ImageModelDefinition,
  hasWebGPU: boolean,
): Promise<LoadedModel> {
  if (!hasWebGPU) return loadAndWarmModel(definition, 'wasm');

  try {
    return await loadAndWarmModel(definition, 'webgpu');
  } catch (webgpuError) {
    console.warn(`${definition.name} could not initialize with WebGPU; falling back to WASM.`, webgpuError);
    try {
      return await loadAndWarmModel(definition, 'wasm');
    } catch (wasmError) {
      throw new Error(
        `WebGPU failed: ${getErrorMessage(webgpuError)}; WASM failed: ${getErrorMessage(wasmError)}`,
      );
    }
  }
}

async function initializeModels(definitions: ImageModelDefinition[]): Promise<LoadedModels> {
  let hasWebGPU = false;
  const gpu = (navigator as NavigatorWithWebGPU).gpu;
  if (gpu) {
    try {
      hasWebGPU = Boolean(await gpu.requestAdapter());
    } catch (error) {
      console.warn('Could not initialize WebGPU; using WASM.', error);
    }
  }

  const models: LoadedModel[] = [];
  const failures: ModelFailure[] = [];

  for (const definition of definitions) {
    try {
      models.push(await loadModel(definition, hasWebGPU));
    } catch (error) {
      const message = getErrorMessage(error);
      console.error(`Could not load ${definition.name} (${definition.id}):`, error);
      failures.push({ modelId: definition.id, name: definition.name, error: message });
    }
  }

  return { models, failures };
}

function getLoadedModels(definitions = DEFAULT_IMAGE_MODELS): Promise<LoadedModels> {
  if (!loadedModelsPromise) {
    loadedModelsPromise = initializeModels(definitions).catch((error: unknown) => {
      loadedModelsPromise = null;
      throw error;
    });
  }
  return loadedModelsPromise;
}

async function classify(image: Blob): Promise<{
  predictions: ModelClassification[];
  failures: ModelFailure[];
}> {
  const loaded = await getLoadedModels();
  if (loaded.models.length === 0) {
    throw new Error(
      `No image detectors loaded. ${loaded.failures.map(({ name, error }) => `${name}: ${error}`).join(' | ')}`,
    );
  }

  const outcomes = await Promise.all(loaded.models.map(async (model, index) => {
    try {
      return {
        model,
        predictions: await model.classifier(image, { top_k: null }),
      };
    } catch (inferenceError) {
      if (model.device === 'wasm') {
        return {
          failure: {
            modelId: model.modelId,
            name: model.name,
            error: getErrorMessage(inferenceError),
          } satisfies ModelFailure,
        };
      }

      console.warn(`${model.name} WebGPU inference failed; retrying with WASM.`, inferenceError);
      try {
        const fallbackModel = await loadAndWarmModel(model.definition, 'wasm');
        loaded.models[index] = fallbackModel;
        return {
          model: fallbackModel,
          predictions: await fallbackModel.classifier(image, { top_k: null }),
        };
      } catch (fallbackError) {
        return {
          failure: {
            modelId: model.modelId,
            name: model.name,
            error: `WebGPU inference failed: ${getErrorMessage(inferenceError)}; WASM fallback failed: ${getErrorMessage(fallbackError)}`,
          } satisfies ModelFailure,
        };
      }
    }
  }));

  const predictions: ModelClassification[] = [];
  const failures = [...loaded.failures];
  for (const outcome of outcomes) {
    if ('failure' in outcome) {
      failures.push(outcome.failure);
    } else {
      const { classifier: _classifier, definition: _definition, ...model } = outcome.model;
      predictions.push({
        ...model,
        predictions: outcome.predictions,
      });
    }
  }

  if (predictions.length === 0) {
    throw new Error(
      `All image detectors failed during inference. ${failures.map(({ name, error }) => `${name}: ${error}`).join(' | ')}`,
    );
  }

  return { predictions, failures };
}

workerScope.addEventListener('message', async (event) => {
  const { id } = event.data;

  try {
    if (event.data.type === 'preload') {
      const loaded = await getLoadedModels(event.data.models);
      if (loaded.models.length === 0) {
        throw new Error(
          `No image detectors loaded. ${loaded.failures.map(({ name, error }) => `${name}: ${error}`).join(' | ')}`,
        );
      }
      workerScope.postMessage({
        id,
        success: true,
        models: loaded.models.map(({ classifier: _classifier, definition: _definition, ...model }) => model),
        failures: loaded.failures,
      });
      return;
    }

    const result = await classify(event.data.image);
    workerScope.postMessage({ id, success: true, ...result });
  } catch (error) {
    workerScope.postMessage({
      id,
      success: false,
      error: getErrorMessage(error),
    });
  }
});
