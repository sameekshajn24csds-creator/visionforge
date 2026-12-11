export const IMAGE_MODEL_ID = 'onnx-community/SMOGY-Ai-images-detector-ONNX';
export const IMAGE_MODEL_DTYPE = 'fp32' as const;

export type ModelDevice = 'webgpu' | 'wasm';
export type ImageClass = 'ai' | 'real';

export function mapModelLabelToClass(label: string): ImageClass | null {
  const normalizedLabel = label.trim().toLowerCase().replace(/[_-]+/g, ' ');
  if (['artificial', 'fake', 'deepfake', 'synthetic', 'generated', 'ai'].includes(normalizedLabel)) {
    return 'ai';
  }
  if (['human', 'real', 'authentic', 'genuine'].includes(normalizedLabel)) {
    return 'real';
  }
  return null;
}
