export type ModelDevice = 'webgpu' | 'wasm';
export type ModelDType = 'q8' | 'fp32';
export type ImageClass = 'ai' | 'real';

export type ImageModelDefinition = {
  id: string;
  name: string;
  dtype: ModelDType;
};

export const AI_DETECTION_THRESHOLD = 0.6;
export const SELECTED_IMAGE_MODELS_KEY = 'visionforge.selected-image-models';

export const DEFAULT_IMAGE_MODELS: ImageModelDefinition[] = [
  {
    id: 'onnx-community/SMOGY-Ai-images-detector-ONNX',
    name: 'SMOGY',
    dtype: 'q8',
  },
];

export function readSelectedImageModels(): ImageModelDefinition[] {
  if (typeof window === 'undefined') return DEFAULT_IMAGE_MODELS;

  try {
    const stored = window.localStorage.getItem(SELECTED_IMAGE_MODELS_KEY);
    if (!stored) return DEFAULT_IMAGE_MODELS;

    const parsed: unknown = JSON.parse(stored);
    if (
      !Array.isArray(parsed) ||
      parsed.length < 1 ||
      parsed.length > 2 ||
      parsed.some((model) =>
        !model ||
        typeof model.id !== 'string' ||
        typeof model.name !== 'string' ||
        (model.dtype !== 'q8' && model.dtype !== 'fp32')
      )
    ) {
      throw new Error('The saved model selection has an invalid format.');
    }

    return parsed as ImageModelDefinition[];
  } catch (error) {
    console.warn('Could not read the saved image detector selection; using the default model.', error);
    return DEFAULT_IMAGE_MODELS;
  }
}

export function saveSelectedImageModels(models: ImageModelDefinition[]): void {
  if (models.length < 1 || models.length > 2) {
    throw new Error('Select one or two image detector models.');
  }
  window.localStorage.setItem(SELECTED_IMAGE_MODELS_KEY, JSON.stringify(models));
}

export function mapModelLabelToClass(label: string): ImageClass | null {
  const normalizedLabel = label.trim().toLowerCase().replace(/[_-]+/g, ' ');
  if (
    /\b(artificial|fake|deepfake|synthetic|generated|ai|stable diffusion|midjourney|dalle|other ai)\b/.test(normalizedLabel)
  ) {
    return 'ai';
  }
  if (/\b(human|real|realism|authentic|genuine)\b/.test(normalizedLabel)) {
    return 'real';
  }
  return null;
}
