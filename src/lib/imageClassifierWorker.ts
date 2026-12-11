import type { ModelDevice } from '@/lib/imageClassifierConfig';
import { IMAGE_MODEL_DTYPE } from '@/lib/imageClassifierConfig';

export type RawClassification = {
  label: string;
  score: number;
};

export type ModelRuntimeInfo = {
  modelId: string;
  configNameOrPath: string | null;
  dtype: typeof IMAGE_MODEL_DTYPE;
  device: ModelDevice;
  id2label: Record<string, string>;
};

export type ClassificationResult = ModelRuntimeInfo & {
  predictions: RawClassification[];
};

type WorkerRequest =
  | { id: number; type: 'preload' }
  | { id: number; type: 'classify'; image: Blob };

type WorkerResponse =
  | { id: number; success: true; result?: ModelRuntimeInfo; predictions?: RawClassification[] }
  | { id: number; success: false; error: string };

type PendingRequest = {
  resolve: (response: WorkerResponse) => void;
  reject: (error: Error) => void;
};

let classifierWorker: Worker | null = null;
let nextRequestId = 0;
const pendingRequests = new Map<number, PendingRequest>();

function rejectPendingRequests(error: Error) {
  for (const pendingRequest of pendingRequests.values()) {
    pendingRequest.reject(error);
  }
  pendingRequests.clear();
}

function getClassifierWorker(): Worker {
  if (!classifierWorker) {
    const worker = new Worker(
      new URL('../workers/imageClassifier.worker.ts', import.meta.url),
      { type: 'module' },
    );

    worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
      const pendingRequest = pendingRequests.get(event.data.id);
      if (!pendingRequest) return;

      pendingRequests.delete(event.data.id);
      pendingRequest.resolve(event.data);
    });

    worker.addEventListener('error', (event: ErrorEvent) => {
      const error = new Error(event.message || 'The image analysis worker failed.');
      rejectPendingRequests(error);
      worker.terminate();
      if (classifierWorker === worker) classifierWorker = null;
    });

    classifierWorker = worker;
  }

  return classifierWorker;
}

function sendWorkerRequest(request: WorkerRequest): Promise<WorkerResponse> {
  return new Promise((resolve, reject) => {
    pendingRequests.set(request.id, { resolve, reject });

    try {
      getClassifierWorker().postMessage(request);
    } catch (error) {
      pendingRequests.delete(request.id);
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}

export async function preloadImageClassifier(): Promise<void> {
  const response = await sendWorkerRequest({ id: ++nextRequestId, type: 'preload' });
  if (response.success === false) throw new Error(response.error);
  if (!response.result) throw new Error('The image worker did not report its loaded model.');
  console.info('Image detector model loaded:', response.result);
}

export async function classifyImageInWorker(image: Blob): Promise<ClassificationResult> {
  const response = await sendWorkerRequest({
    id: ++nextRequestId,
    type: 'classify',
    image,
  });

  if (response.success === false) throw new Error(response.error);
  if (!response.result) throw new Error('The image worker did not report its loaded model.');
  if (!response.predictions) throw new Error('The image model returned no classification results.');
  return { ...response.result, predictions: response.predictions };
}
