export const IMAGE_MODEL_DTYPE = 'fp32' as const;

export const IMAGE_MODELS = [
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
] as const;

export type ModelDevice = 'webgpu' | 'wasm';
export type ImageClass = 'ai' | 'real';

export function mapModelLabelToClass(label: string): ImageClass | null {
  const normalizedLabel = label.trim().toLowerCase().replace(/[_-]+/g, ' ');
  if ([
    'artificial',
    'fake',
    'deepfake',
    'synthetic',
    'generated',
    'ai',
    'ai generated',
    'stable diffusion',
    'midjourney',
    'dalle',
    'other ai',
  ].includes(normalizedLabel)) {
    return 'ai';
  }
  if (['human', 'real', 'authentic', 'genuine'].includes(normalizedLabel)) {
    return 'real';
  }
  return null;
}
