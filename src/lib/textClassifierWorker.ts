export type TextClassificationResult = {
  modelId: string;
  device: 'webgpu' | 'wasm';
  aiScore: number;
};

type WorkerResponse =
  | { id: number; success: true; result: TextClassificationResult }
  | { id: number; success: false; error: string };

type PendingRequest = {
  resolve: (response: WorkerResponse) => void;
  reject: (error: Error) => void;
};

let classifierWorker: Worker | null = null;
let nextRequestId = 0;
const pendingRequests = new Map<number, PendingRequest>();

function rejectPendingRequests(error: Error): void {
  for (const pendingRequest of pendingRequests.values()) {
    pendingRequest.reject(error);
  }
  pendingRequests.clear();
}

function getClassifierWorker(): Worker {
  if (!classifierWorker) {
    const worker = new Worker(
      new URL('../workers/textClassifier.worker.ts', import.meta.url),
      { type: 'module' },
    );

    worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
      const pendingRequest = pendingRequests.get(event.data.id);
      if (!pendingRequest) return;

      pendingRequests.delete(event.data.id);
      pendingRequest.resolve(event.data);
    });

    worker.addEventListener('error', (event: ErrorEvent) => {
      const error = new Error(event.message || 'The text classification worker failed.');
      rejectPendingRequests(error);
      worker.terminate();
      if (classifierWorker === worker) classifierWorker = null;
    });

    classifierWorker = worker;
  }

  return classifierWorker;
}

export function classifyTextInWorker(text: string): Promise<TextClassificationResult> {
  return new Promise((resolve, reject) => {
    const id = ++nextRequestId;
    pendingRequests.set(id, {
      resolve: (response) => {
        if (response.success === true) resolve(response.result);
        else reject(new Error(response.error));
      },
      reject,
    });

    try {
      getClassifierWorker().postMessage({ id, text });
    } catch (error) {
      pendingRequests.delete(id);
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}
