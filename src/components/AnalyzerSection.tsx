import { useState, useCallback, useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import { Upload, FileVideo, FileImage, X, Loader2, AlertTriangle, CheckCircle, ChevronDown } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { Progress } from '@/components/ui/progress';
import { Textarea } from '@/components/ui/textarea';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { toast } from 'sonner';
import { useAuth } from '@/hooks/useAuth';
import { supabase } from '@/integrations/supabase/client';
import { useNavigate } from 'react-router-dom';
import {
  classifyImageInWorker,
  preloadImageClassifier,
  type ClassificationFailure,
  type ClassificationResult,
} from '@/lib/imageClassifierWorker';
import {
  DEFAULT_IMAGE_MODELS,
  mapModelLabelToClass,
  type ModelDevice,
} from '@/lib/imageClassifierConfig';
import { classifyTextInWorker } from '@/lib/textClassifierWorker';
import {
  TEXT_CLASSIFIER_MODEL_ID,
  TEXT_CLASSIFIER_MODEL_IDS,
} from '@/lib/textClassifierConfig';
import { calculateSentenceVariation, estimateAiTextScore } from '@/lib/textHeuristic';
import {
  readImageMetadata,
  scanProvenanceMarkers,
  type CameraMetadataStatus,
} from '@/lib/imageMetadata';

const TEXT_MIN_LENGTH = 50;
const TEXT_MAX_LENGTH = 5000;
const TEXT_AI_SCORE_CUTOFF = 0.5;
const VIDEO_FRAME_COUNT = 8;
const VIDEO_MAX_SIZE_BYTES = 50 * 1024 * 1024;
const VIDEO_AI_SCORE_CUTOFF = 0.5;
const IMAGE_AI_SCORE_CUTOFF = 0.5;
const PROVENANCE_CONFIDENCE = 0.95;
const VIDEO_FRAME_MAX_DIMENSION = 1024;
const SUPPORTED_VIDEO_EXTENSION = /\.(mp4|webm|mov)$/i;
const SMOGY_MODEL_ID = 'onnx-community/SMOGY-Ai-images-detector-ONNX';

type AnalysisStep = 'idle' | 'loading-model' | 'classifying';
type VideoFrameResult = {
  index: number;
  timeSeconds: number;
  aiScore: number;
  preview: string;
  device: ModelDevice;
};

type VideoAnalysisResult = {
  verdict: 'ai' | 'real';
  averageAiScore: number;
  confidence: number;
  temporalConsistency: number;
  frames: VideoFrameResult[];
  analysisTime: number;
  metadataFindings: string[];
  aiProvenanceReasons: string[];
  hasCameraMetadata: boolean;
};

type ScoredModelResult = ClassificationResult & {
  aiScore: number;
  realScore: number;
};

type AnalysisResult = {
  models: ScoredModelResult[];
  failures: ClassificationFailure[];
  verdict: 'ai' | 'real';
  confidence: number;
  aiScore: number;
  realScore: number;
  analysisTime: number;
  cameraMetadata: CameraMetadataStatus;
  hasCameraMetadata: boolean;
  metadataFindings: string[];
  aiProvenanceReasons: string[];
};

type TextAnalysisResult = {
  verdict: 'human' | 'ai';
  aiScore: number;
  confidence: number;
  sentenceVariation: number;
  modelId: string;
  device?: ModelDevice;
  source: 'model' | 'heuristic';
  modelError?: string;
};

function getScoreForClass(
  predictions: ClassificationResult['predictions'],
  imageClass: 'ai' | 'real',
): number {
  const classPredictions = predictions.filter(({ label }) => mapModelLabelToClass(label) === imageClass);
  if (
    classPredictions.length === 0 ||
    classPredictions.some(({ score }) => !Number.isFinite(score) || score < 0 || score > 1)
  ) {
    throw new Error(`The image model did not return a valid ${imageClass} score.`);
  }
  const score = classPredictions.reduce((total, prediction) => total + prediction.score, 0);
  if (score > 1.0001) throw new Error(`The image model returned an invalid ${imageClass} score.`);
  return score;
}

function getDisplayLabelMapping(label: string): 'fake' | 'real' | 'unmapped' {
  const mappedClass = mapModelLabelToClass(label);
  if (mappedClass === 'ai') return 'fake';
  return mappedClass ?? 'unmapped';
}

function MetricBar({
  label,
  value,
  verdict,
}: {
  label: string;
  value: number | null;
  verdict: 'ai' | 'real';
}) {
  const boundedValue = value === null ? null : Math.max(0, Math.min(100, value));

  return (
    <div className="space-y-2 rounded-lg border border-border/60 bg-secondary/20 p-3">
      <div className="flex items-center justify-between gap-3 text-sm">
        <span className="font-medium">{label}</span>
        <span className="font-display font-semibold">
          {boundedValue === null ? 'N/A' : `${boundedValue.toFixed(0)}%`}
        </span>
      </div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={boundedValue ?? undefined}
        aria-valuetext={boundedValue === null ? 'Not available' : `${boundedValue.toFixed(0)}%`}
        className="h-2 overflow-hidden rounded-full bg-secondary"
      >
        {boundedValue !== null && (
          <div
            className={`h-full rounded-full transition-all ${
              verdict === 'ai' ? 'bg-destructive' : 'bg-neon-green'
            }`}
            style={{ width: `${boundedValue}%` }}
          />
        )}
      </div>
    </div>
  );
}

function isVideoUpload(file: File): boolean {
  return file.type.startsWith('video/') || SUPPORTED_VIDEO_EXTENSION.test(file.name);
}

function getUploadError(file: File): string | null {
  if (isVideoUpload(file)) {
    if (!SUPPORTED_VIDEO_EXTENSION.test(file.name)) {
      return 'Unsupported video format. Upload an MP4, WebM, or MOV file.';
    }
    if (file.size > VIDEO_MAX_SIZE_BYTES) {
      return 'Video is too large. The maximum supported size is 50 MB.';
    }
    return null;
  }

  if (!file.type.startsWith('image/')) {
    return 'Unsupported file. Upload an image or an MP4, WebM, or MOV video.';
  }
  return null;
}

function waitForVideoMetadata(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && Number.isFinite(video.duration)) {
    return Promise.resolve();
  }

  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error('Could not read video metadata. The file may be damaged or use an unsupported codec.'));
    }, 20000);
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('loadedmetadata', handleMetadata);
      video.removeEventListener('error', handleError);
    };
    const handleMetadata = () => {
      cleanup();
      if (!Number.isFinite(video.duration) || video.duration <= 0) {
        reject(new Error('The video has no valid duration.'));
        return;
      }
      resolve();
    };
    const handleError = () => {
      cleanup();
      reject(new Error('Could not load this video. Check that it is a valid MP4, WebM, or MOV file.'));
    };

    video.addEventListener('loadedmetadata', handleMetadata);
    video.addEventListener('error', handleError);
    video.load();
  });
}

function seekVideo(video: HTMLVideoElement, timeSeconds: number, frameNumber: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error(`Could not seek to frame ${frameNumber}. The video may be damaged or use an unsupported codec.`));
    }, 15000);
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('seeked', handleSeeked);
      video.removeEventListener('error', handleError);
    };
    const handleSeeked = () => {
      cleanup();
      resolve();
    };
    const handleError = () => {
      cleanup();
      reject(new Error(`Could not seek to frame ${frameNumber}. The video may be damaged or use an unsupported codec.`));
    };

    video.addEventListener('seeked', handleSeeked);
    video.addEventListener('error', handleError);
    try {
      video.currentTime = timeSeconds;
    } catch (error) {
      cleanup();
      reject(new Error(
        `Could not seek to frame ${frameNumber}: ${error instanceof Error ? error.message : String(error)}`,
      ));
    }
  });
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => blob
        ? resolve(blob)
        : reject(new Error('Could not extract an image from the video frame.')),
      'image/jpeg',
      0.88,
    );
  });
}

export function AnalyzerSection() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const videoElementRef = useRef<HTMLVideoElement>(null);
  const [isAnalyzingVideo, setIsAnalyzingVideo] = useState(false);
  const [videoFrameProgress, setVideoFrameProgress] = useState(0);
  const [videoResult, setVideoResult] = useState<VideoAnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState<AnalysisStep>('idle');
  const [modelState, setModelState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [modelError, setModelError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isTechnicalDetailsOpen, setIsTechnicalDetailsOpen] = useState(false);
  const [isRunningImageTest, setIsRunningImageTest] = useState(false);
  const testImageInputRef = useRef<HTMLInputElement>(null);
  const [activeTab, setActiveTab] = useState('image');
  const [text, setText] = useState('');
  const [isTextAnalyzing, setIsTextAnalyzing] = useState(false);
  const [textResult, setTextResult] = useState<TextAnalysisResult | null>(null);

  const { user } = useAuth();
  const navigate = useNavigate();

  useEffect(() => {
    let active = true;
    preloadImageClassifier(DEFAULT_IMAGE_MODELS)
      .then(() => {
        if (active) {
          setModelState('ready');
          setModelError(null);
        }
      })
      .catch((error: unknown) => {
        console.error('Could not preload the image classification model:', error);
        if (active) {
          setModelState('error');
          setModelError(error instanceof Error ? error.message : String(error));
        }
      });

    return () => {
      active = false;
    };
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (!droppedFile) return;
    const uploadError = getUploadError(droppedFile);
    if (uploadError) {
      toast.error(uploadError);
      return;
    }
    setFile(droppedFile);
    setPreview(URL.createObjectURL(droppedFile));
    setResult(null);
    setVideoResult(null);
  }, []);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    e.target.value = '';
    if (!selectedFile) return;
    const uploadError = getUploadError(selectedFile);
    if (uploadError) {
      toast.error(uploadError);
      return;
    }
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setVideoResult(null);
  };

  const clearFile = () => {
    if (isAnalyzing || isAnalyzingVideo) return;
    setFile(null);
    setPreview(null);
    setResult(null);
    setVideoResult(null);
    setVideoFrameProgress(0);
  };

  const saveAnalysisToHistory = async (analysisResult: AnalysisResult) => {
    if (!user || !file) return;

    const { error } = await supabase.from('analysis_history').insert({
      user_id: user.id,
      file_name: file.name,
      file_type: file.type,
      file_size: file.size,
      is_deepfake: analysisResult.verdict === 'ai',
      confidence: analysisResult.confidence * 100,
    });

    if (error) {
      console.error('Failed to save analysis:', error);
    }
  };

  const analyzeFile = async () => {
    if (!file || isAnalyzing) return;
    if (!file.type.startsWith('image/')) {
      toast.error('The image analysis model only supports image files.');
      return;
    }

    setIsAnalyzing(true);
    const analysisStartedAt = performance.now();
    setAnalysisStep(modelState === 'ready' ? 'classifying' : 'loading-model');
    setResult(null);

    try {
      const classificationPromise = classifyImageInWorker(file).catch((error: unknown) => {
        setModelState('error');
        setModelError(error instanceof Error ? error.message : String(error));
        throw error;
      });
      const [classifications, imageMetadata] = await Promise.all([
        classificationPromise,
        readImageMetadata(file),
      ]);
      setModelState('ready');
      setModelError(null);
      if (classifications.predictions.length === 0) {
        throw new Error('The image detectors returned no classification results.');
      }

      const failures = [...classifications.failures];
      const models: ScoredModelResult[] = [];
      for (const model of classifications.predictions) {
        try {
          models.push({
            ...model,
            aiScore: getScoreForClass(model.predictions, 'ai'),
            realScore: getScoreForClass(model.predictions, 'real'),
          });
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          console.error(`${model.name} returned unusable scores:`, error);
          failures.push({ modelId: model.modelId, name: model.name, error: message });
        }
      }

      if (models.length === 0) {
        throw new Error('No image detectors returned usable AI and real scores.');
      }

      const smogyModel = models.find(({ modelId }) => modelId === SMOGY_MODEL_ID);
      if (!smogyModel) {
        throw new Error('The SMOGY model did not return a usable classification.');
      }

      const aiScore = smogyModel.aiScore;
      const realScore = smogyModel.realScore;
      const hasAiProvenance = imageMetadata.aiProvenanceReasons.length > 0;
      const verdict = hasAiProvenance || aiScore >= IMAGE_AI_SCORE_CUTOFF ? 'ai' : 'real';
      const confidence = hasAiProvenance
        ? PROVENANCE_CONFIDENCE
        : verdict === 'ai'
          ? aiScore
          : realScore;
      const data: AnalysisResult = {
        models,
        failures,
        verdict,
        confidence,
        aiScore,
        realScore,
        analysisTime: performance.now() - analysisStartedAt,
        cameraMetadata: imageMetadata.cameraMetadata,
        hasCameraMetadata: imageMetadata.hasCameraMetadata,
        metadataFindings: imageMetadata.findings,
        aiProvenanceReasons: imageMetadata.aiProvenanceReasons,
      };

      for (const model of models) {
        console.log('Image detector output:', {
          modelId: model.modelId,
          name: model.name,
          dtype: model.dtype,
          device: model.device,
          configNameOrPath: model.configNameOrPath,
          id2label: model.id2label,
          predictions: model.predictions,
        });
      }
      for (const failure of failures) {
        console.error(`Image detector ${failure.name} failed:`, failure.error);
      }

      setResult(data);
      if (user) await saveAnalysisToHistory(data);
      toast.success('Analysis complete!');
    } catch (error) {
      console.error('Image analysis request failed:', error);
      toast.error(error instanceof Error ? error.message : 'Image analysis failed. Please try again.');
    } finally {
      setIsAnalyzing(false);
      setAnalysisStep('idle');
    }
  };

  const analyzeVideo = async () => {
    if (!file || !isVideoUpload(file) || isAnalyzingVideo) return;
    const uploadError = getUploadError(file);
    if (uploadError) {
      toast.error(uploadError);
      return;
    }

    const video = videoElementRef.current;
    if (!video) {
      toast.error('The video could not be prepared for analysis. Please select it again.');
      return;
    }

    setIsAnalyzingVideo(true);
    setVideoFrameProgress(0);
    setVideoResult(null);
    const analysisStartedAt = performance.now();

    try {
      await waitForVideoMetadata(video);
      const duration = video.duration;
      const frameResults: VideoFrameResult[] = [];

      for (let index = 0; index < VIDEO_FRAME_COUNT; index += 1) {
        setVideoFrameProgress(index + 1);
        const timeSeconds = ((index + 0.5) / VIDEO_FRAME_COUNT) * duration;
        await seekVideo(video, timeSeconds, index + 1);

        const sourceWidth = video.videoWidth;
        const sourceHeight = video.videoHeight;
        if (sourceWidth === 0 || sourceHeight === 0) {
          throw new Error(`Could not decode frame ${index + 1} from this video.`);
        }
        const scale = Math.min(1, VIDEO_FRAME_MAX_DIMENSION / Math.max(sourceWidth, sourceHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(sourceWidth * scale));
        canvas.height = Math.max(1, Math.round(sourceHeight * scale));
        const context = canvas.getContext('2d');
        if (!context) throw new Error('Could not create a canvas to extract video frames.');
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const frameBlob = await canvasToBlob(canvas);
        const classifications = await classifyImageInWorker(frameBlob).catch((error: unknown) => {
          setModelState('error');
          setModelError(error instanceof Error ? error.message : String(error));
          throw error;
        });
        setModelState('ready');
        setModelError(null);
        const smogyClassification = classifications.predictions.find(
          ({ modelId }) => modelId === SMOGY_MODEL_ID,
        );
        if (!smogyClassification) {
          throw new Error(`The image model returned no valid AI score for video frame ${index + 1}.`);
        }

        frameResults.push({
          index: index + 1,
          timeSeconds,
          aiScore: getScoreForClass(smogyClassification.predictions, 'ai'),
          preview: canvas.toDataURL('image/jpeg', 0.72),
          device: smogyClassification.device,
        });
      }

      const averageAiScore =
        frameResults.reduce((total, frame) => total + frame.aiScore, 0) / frameResults.length;
      const frameScores = frameResults.map(({ aiScore }) => aiScore);
      const temporalConsistency =
        100 - (Math.max(...frameScores) - Math.min(...frameScores)) * 100;
      const videoProvenanceFindings = await scanProvenanceMarkers(file);
      const hasVideoProvenanceMarker = videoProvenanceFindings.length > 0;
      const provenanceReasons = videoProvenanceFindings
        .map((finding) => `${finding} found in file bytes`);
      const verdict = hasVideoProvenanceMarker || averageAiScore >= VIDEO_AI_SCORE_CUTOFF
        ? 'ai'
        : 'real';
      setVideoResult({
        verdict,
        averageAiScore,
        confidence: hasVideoProvenanceMarker
          ? PROVENANCE_CONFIDENCE
          : verdict === 'ai'
            ? averageAiScore
            : 1 - averageAiScore,
        temporalConsistency,
        frames: frameResults,
        analysisTime: performance.now() - analysisStartedAt,
        metadataFindings: videoProvenanceFindings,
        aiProvenanceReasons: provenanceReasons,
        hasCameraMetadata: false,
      });
      toast.success('Video analysis complete!');
    } catch (error) {
      console.error('Video analysis failed:', error);
      toast.error(error instanceof Error ? error.message : 'Video analysis failed. Please try another file.');
    } finally {
      setIsAnalyzingVideo(false);
    }
  };

  const runThreeImageTest = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const images = Array.from(event.target.files ?? []);
    event.target.value = '';

    if (images.length !== 3) {
      toast.error('Select exactly 3 images for the detector test.');
      return;
    }
    if (images.some((image) => !image.type.startsWith('image/'))) {
      toast.error('The detector test only accepts image files.');
      return;
    }

    setIsRunningImageTest(true);
    console.group('Image detector 3-image verification');
    try {
      const summary: Array<{
        image: string;
        model: string;
        predictions: ClassificationResult['predictions'];
      }> = [];
      for (const [index, image] of images.entries()) {
        const classification = await classifyImageInWorker(image);

        console.group(`Image ${index + 1}: ${image.name}`);
        for (const model of classification.predictions) {
          console.group(`${model.name}: ${model.modelId}`);
          console.log('Model runtime:', {
            configNameOrPath: model.configNameOrPath,
            device: model.device,
            dtype: model.dtype,
          });
          console.log('Config id2label and fake/real mapping:', Object.entries(model.id2label).map(([labelId, label]) => ({
            labelId,
            label,
            mapsTo: getDisplayLabelMapping(label),
          })));
          console.log('Raw output labels and scores:', model.predictions);
          console.table(model.predictions.map(({ label, score }) => ({
            label,
            score,
            mapsTo: getDisplayLabelMapping(label),
          })));
          console.groupEnd();
          summary.push({
            image: image.name,
            model: model.name,
            predictions: model.predictions,
          });
        }
        for (const failure of classification.failures) {
          console.error(`${failure.name} failed:`, failure.error);
        }
        console.groupEnd();
      }

      console.table(summary.map(({ image, model, predictions }) => ({
        image,
        model,
        ...Object.fromEntries(predictions.map(({ label, score }) => [label, score])),
      })));
      toast.success('3-image detector test complete. See the console for raw scores.');
    } catch (error) {
      console.error('3-image detector test failed:', error);
      toast.error(error instanceof Error ? error.message : 'The 3-image detector test failed.');
    } finally {
      console.groupEnd();
      setIsRunningImageTest(false);
    }
  };

  const analyzeText = async () => {
    if (text.length < TEXT_MIN_LENGTH || isTextAnalyzing) return;

    setIsTextAnalyzing(true);
    setTextResult(null);

    try {
      let aiScore: number;
      let modelId: string = TEXT_CLASSIFIER_MODEL_ID;
      let device: ModelDevice | undefined;
      let source: TextAnalysisResult['source'] = 'model';
      let modelErrorMessage: string | undefined;
      const sentenceVariation = calculateSentenceVariation(text);

      try {
        const classification = await classifyTextInWorker(text);
        aiScore = classification.aiScore;
        modelId = classification.modelId;
        device = classification.device;
      } catch (modelError) {
        console.warn('Text detector model unavailable; using the local heuristic estimate.', modelError);
        aiScore = estimateAiTextScore(text);
        source = 'heuristic';
        modelErrorMessage = modelError instanceof Error ? modelError.message : String(modelError);
      }

      const verdict = aiScore >= TEXT_AI_SCORE_CUTOFF ? 'ai' : 'human';
      setTextResult({
        verdict,
        aiScore,
        confidence: verdict === 'ai' ? aiScore : 1 - aiScore,
        sentenceVariation,
        modelId,
        device,
        source,
        modelError: modelErrorMessage,
      });
    } catch (error) {
      console.error('Text analysis request failed:', error);
      toast.error(error instanceof Error ? error.message : 'Text analysis failed. Please try again.');
    } finally {
      setIsTextAnalyzing(false);
    }
  };

  const textVerdict: { label: string; tone: 'ai' | 'real' } = textResult?.verdict === 'ai'
    ? { label: 'AI-GENERATED', tone: 'ai' }
    : { label: 'HUMAN-WRITTEN', tone: 'real' };

  return (
    <section id="analyzer" className="scroll-mt-24 py-24 relative">
      <div className="container mx-auto px-4">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <h2 className="font-display text-4xl md:text-5xl font-bold mb-4">
            <span className="text-gradient">ANALYZE</span> MEDIA
          </h2>
          <p className="text-muted-foreground text-lg max-w-xl mx-auto">
            Analyze images or text for signs of AI manipulation
          </p>
          {!user && (
            <p className="text-sm text-muted-foreground mt-2">
              <button onClick={() => navigate('/auth')} className="text-primary hover:underline">
                Sign in
              </button>
              {' '}to save your analysis history
            </p>
          )}
        </motion.div>

        <div className="max-w-4xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6, delay: 0.2 }}
            className="glass-card p-8"
          >
            <Tabs value={activeTab} onValueChange={setActiveTab}>
              <TabsList className="grid w-full max-w-sm grid-cols-2 mx-auto mb-6">
                <TabsTrigger value="image">Image Analyzer</TabsTrigger>
                <TabsTrigger value="text">Text Analyzer</TabsTrigger>
              </TabsList>

              <TabsContent value="image">
                {modelError && (
                  <p role="alert" className="mb-4 break-words text-sm text-destructive">
                    Image model failed to load: {modelError}
                  </p>
                )}
                {!file ? (
                  <div
                    onDrop={handleDrop}
                    onDragOver={(e) => e.preventDefault()}
                    className="upload-zone flex flex-col items-center justify-center min-h-[300px] cursor-pointer"
                    onClick={() => document.getElementById('file-input')?.click()}
                  >
                    <Upload className="w-16 h-16 text-primary mb-6" />
                    <h3 className="font-display text-xl mb-2">Drop your file here</h3>
                    <p className="text-muted-foreground mb-4">or click to browse</p>
                    <div className="flex gap-4 text-sm text-muted-foreground">
                      <span className="flex items-center gap-1">
                        <FileVideo className="w-4 h-4" /> Video
                      </span>
                      <span className="flex items-center gap-1">
                        <FileImage className="w-4 h-4" /> Image
                      </span>
                    </div>
                    <p className="mt-3 text-xs text-muted-foreground">
                      Video formats: MP4, WebM, and MOV · Maximum size: 50 MB
                    </p>
                    <input
                      id="file-input"
                      type="file"
                      accept="image/*,.mp4,.webm,.mov,video/mp4,video/webm,video/quicktime"
                      onChange={handleFileSelect}
                      className="hidden"
                    />
                  </div>
                ) : (
                  <div className="space-y-6">
                    {/* File preview */}
                    <div className="relative rounded-xl overflow-hidden bg-secondary/50">
                      <button
                        onClick={clearFile}
                        className="absolute top-4 right-4 z-10 p-2 rounded-full bg-background/80 hover:bg-background transition-colors"
                      >
                        <X className="w-4 h-4" />
                      </button>
                      {isVideoUpload(file) ? (
                        <video
                          src={preview!}
                          controls
                          className="w-full max-h-[400px] object-contain"
                        />
                      ) : (
                        <img
                          src={preview!}
                          alt="Preview"
                          className="w-full max-h-[400px] object-contain"
                        />
                      )}
                    </div>
                    {isVideoUpload(file) && (
                      <video
                        ref={videoElementRef}
                        src={preview ?? undefined}
                        preload="metadata"
                        muted
                        playsInline
                        className="hidden"
                        aria-hidden="true"
                      />
                    )}

                    {isAnalyzing && (
                      <div className="flex items-start gap-3 rounded-lg bg-secondary/40 p-4" aria-live="polite">
                        <Loader2 className="mt-0.5 h-5 w-5 shrink-0 animate-spin text-primary" />
                        <div>
                          <p className="font-medium">
                            {analysisStep === 'loading-model'
                              ? 'Loading model...'
                              : 'Analyzing image...'}
                          </p>
                          <p className="text-sm text-muted-foreground">
                            {analysisStep === 'loading-model'
                              ? 'Loading and warming the selected model in your browser. The first download may take a while.'
                              : 'Running the model locally in your browser.'}
                          </p>
                        </div>
                      </div>
                    )}
                    {isAnalyzingVideo && (
                      <div className="flex items-start gap-3 rounded-lg bg-secondary/40 p-4" aria-live="polite">
                        <Loader2 className="mt-0.5 h-5 w-5 shrink-0 animate-spin text-primary" />
                        <div className="w-full space-y-2">
                          <p className="font-medium">
                            {videoFrameProgress === 0
                              ? 'Preparing video...'
                              : `Analyzing frame ${videoFrameProgress} of ${VIDEO_FRAME_COUNT}`}
                          </p>
                          <Progress
                            value={(videoFrameProgress / VIDEO_FRAME_COUNT) * 100}
                            className="h-2"
                          />
                          <p className="text-sm text-muted-foreground">
                            Extracting evenly spaced frames and analyzing them locally.
                          </p>
                        </div>
                      </div>
                    )}

                    {/* Results */}
                    {result && !isAnalyzing && (
                      <motion.div
                        initial={{ opacity: 0, scale: 0.95 }}
                        animate={{ opacity: 1, scale: 1 }}
                        className="space-y-6"
                      >
                        <div className={`rounded-xl border p-6 text-center ${
                          result.verdict === 'ai'
                            ? 'border-destructive/50 bg-destructive/10'
                            : 'border-neon-green/50 bg-neon-green/10'
                        }`}>
                          <div className="flex flex-col items-center gap-2">
                            {result.verdict === 'ai' ? (
                              <AlertTriangle className="h-12 w-12 text-destructive" />
                            ) : (
                              <CheckCircle className="h-12 w-12 text-neon-green" />
                            )}
                            <h3 className={`font-display text-3xl font-bold tracking-wide ${
                              result.verdict === 'ai' ? 'text-destructive' : 'text-neon-green'
                            }`}>
                              {result.verdict === 'ai' ? 'DEEPFAKE DETECTED' : 'AUTHENTIC'}
                            </h3>
                            <p className="text-sm text-muted-foreground">
                              Confidence: {(result.confidence * 100).toFixed(0)}%
                            </p>
                            {result.aiProvenanceReasons.length > 0 && (
                              <p className="text-xs text-muted-foreground">
                                AI provenance metadata found
                              </p>
                            )}
                            {!result.hasCameraMetadata && result.aiProvenanceReasons.length === 0 && (
                              <p className="text-xs text-muted-foreground">
                                No camera metadata. Result is less reliable.
                              </p>
                            )}
                          </div>
                        </div>

                        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                          <MetricBar
                            label="Artifact Detection"
                            value={result.aiScore * 100}
                            verdict={result.verdict}
                          />
                          <MetricBar
                            label="Provenance Check"
                            value={result.aiProvenanceReasons.length > 0 ? 100 : 0}
                            verdict={result.verdict}
                          />
                          <MetricBar
                            label="Camera Metadata"
                            value={result.hasCameraMetadata ? 100 : 0}
                            verdict={result.verdict}
                          />
                          <MetricBar
                            label="Temporal Consistency"
                            value={null}
                            verdict={result.verdict}
                          />
                        </div>

                        <p className="text-center text-xs text-muted-foreground">
                          AI estimate, not proof.
                        </p>
                        <Collapsible
                          open={isTechnicalDetailsOpen}
                          onOpenChange={setIsTechnicalDetailsOpen}
                          className="rounded-md border border-border/60"
                        >
                          <CollapsibleTrigger className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-muted-foreground">
                            Technical details
                            <ChevronDown className={`h-4 w-4 transition-transform ${isTechnicalDetailsOpen ? 'rotate-180' : ''}`} />
                          </CollapsibleTrigger>
                          <CollapsibleContent className="space-y-2 border-t border-border/60 px-3 py-3 text-xs">
                            <p>Analyzed in {(result.analysisTime / 1000).toFixed(1)}s</p>
                            <p>Image AI score cutoff: {(IMAGE_AI_SCORE_CUTOFF * 100).toFixed(0)}%</p>
                            <p>Metadata found: {result.metadataFindings.length > 0
                              ? result.metadataFindings.join(' · ')
                              : 'No supported metadata fields.'}</p>
                            {result.aiProvenanceReasons.length > 0 && (
                              <p>AI provenance reason: {result.aiProvenanceReasons.join('; ')}</p>
                            )}
                            {result.models.map((model) => (
                              <div key={model.modelId} className="space-y-1 border-t border-border/60 pt-2">
                                <p className="font-medium">{model.name}</p>
                                <p>
                                  Model ID: <code className="break-all">{model.modelId}</code>
                                </p>
                                <p>
                                  Runtime: {model.device === 'webgpu' ? 'WebGPU' : 'WASM'} · {model.dtype}
                                </p>
                                <p>
                                  Scores: AI {(model.aiScore * 100).toFixed(2)}% · Real {(model.realScore * 100).toFixed(2)}%
                                </p>
                                <p>
                                  Model config name: <code className="break-all">{model.configNameOrPath ?? 'not set'}</code>
                                </p>
                                <div>
                                  <p className="mb-1 font-medium">Config id2label and mapping</p>
                                  {Object.entries(model.id2label).map(([index, label]) => (
                                    <p key={index}>
                                      {index}: {label} → {getDisplayLabelMapping(label)}
                                    </p>
                                  ))}
                                </div>
                                <div>
                                  <p className="mb-1 font-medium">Raw output labels and scores</p>
                                  {model.predictions.map(({ label, score }, index) => (
                                    <p key={`${label}-${index}`}>
                                      {label}: {score.toFixed(6)} → {getDisplayLabelMapping(label)}
                                    </p>
                                  ))}
                                </div>
                              </div>
                            ))}
                            {result.failures.map((failure) => (
                              <p key={failure.modelId}>
                                {failure.name} ({failure.modelId}) failed: {failure.error}
                              </p>
                            ))}
                            <div className="space-y-1 border-t border-border/60 pt-2">
                              <p>Select exactly 3 images, including a real photo and an AI-generated image, to log their raw scores.</p>
                              <input
                                ref={testImageInputRef}
                                type="file"
                                accept="image/*"
                                multiple
                                className="hidden"
                                onChange={runThreeImageTest}
                              />
                              <Button
                                type="button"
                                variant="outline"
                                size="sm"
                                disabled={isRunningImageTest}
                                onClick={() => testImageInputRef.current?.click()}
                              >
                                {isRunningImageTest ? 'Testing images...' : 'Run 3-image console test'}
                              </Button>
                            </div>
                          </CollapsibleContent>
                        </Collapsible>
                        {user && (
                          <p className="text-sm text-center text-muted-foreground">
                            ✓ Analysis saved to your history
                          </p>
                        )}
                      </motion.div>
                    )}
                    {videoResult && !isAnalyzingVideo && (
                      <motion.div
                        initial={{ opacity: 0, scale: 0.95 }}
                        animate={{ opacity: 1, scale: 1 }}
                        className="space-y-6"
                        aria-live="polite"
                      >
                        <div className={`rounded-xl border p-6 text-center ${
                          videoResult.verdict === 'ai'
                            ? 'border-destructive/50 bg-destructive/10'
                            : 'border-neon-green/50 bg-neon-green/10'
                        }`}>
                          <div className="flex flex-col items-center gap-2">
                            {videoResult.verdict === 'ai' ? (
                              <AlertTriangle className="h-12 w-12 text-destructive" />
                            ) : (
                              <CheckCircle className="h-12 w-12 text-neon-green" />
                            )}
                            <h3 className={`font-display text-3xl font-bold tracking-wide ${
                              videoResult.verdict === 'ai' ? 'text-destructive' : 'text-neon-green'
                            }`}>
                              {videoResult.verdict === 'ai' ? 'DEEPFAKE DETECTED' : 'AUTHENTIC'}
                            </h3>
                            <p className="text-sm text-muted-foreground">
                              Confidence: {(videoResult.confidence * 100).toFixed(0)}%
                            </p>
                            {videoResult.aiProvenanceReasons.length > 0 && (
                              <p className="text-xs text-muted-foreground">
                                AI provenance metadata found
                              </p>
                            )}
                          </div>
                        </div>

                        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                          <MetricBar
                            label="Artifact Detection"
                            value={videoResult.averageAiScore * 100}
                            verdict={videoResult.verdict}
                          />
                          <MetricBar
                            label="Provenance Check"
                            value={videoResult.aiProvenanceReasons.length > 0 ? 100 : 0}
                            verdict={videoResult.verdict}
                          />
                          <MetricBar
                            label="Camera Metadata"
                            value={videoResult.hasCameraMetadata ? 100 : 0}
                            verdict={videoResult.verdict}
                          />
                          <MetricBar
                            label="Temporal Consistency"
                            value={videoResult.temporalConsistency}
                            verdict={videoResult.verdict}
                          />
                        </div>

                        <div>
                          <h4 className="mb-3 text-sm font-medium">Frame scores</h4>
                          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                            {videoResult.frames.map((frame) => (
                              <div key={frame.index} className="overflow-hidden rounded-lg border border-border/60">
                                <img
                                  src={frame.preview}
                                  alt={`Video frame ${frame.index}`}
                                  className="aspect-video w-full object-cover"
                                />
                                <div className="space-y-1 p-2 text-xs">
                                  <p className="font-medium">
                                    Frame {frame.index} · {(frame.timeSeconds).toFixed(1)}s
                                  </p>
                                  <p className="text-muted-foreground">
                                    AI score: {(frame.aiScore * 100).toFixed(1)}%
                                  </p>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        <p className="text-center text-xs text-muted-foreground">
                          Analyzed in {(videoResult.analysisTime / 1000).toFixed(1)}s
                        </p>
                        <p className="text-center text-xs text-muted-foreground">
                          AI estimate, not proof.
                        </p>
                        <Collapsible
                          open={isTechnicalDetailsOpen}
                          onOpenChange={setIsTechnicalDetailsOpen}
                          className="rounded-md border border-border/60"
                        >
                          <CollapsibleTrigger className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-muted-foreground">
                            Technical details
                            <ChevronDown className={`h-4 w-4 transition-transform ${isTechnicalDetailsOpen ? 'rotate-180' : ''}`} />
                          </CollapsibleTrigger>
                          <CollapsibleContent className="space-y-2 border-t border-border/60 px-3 py-3 text-xs">
                            <p>
                              Runtime: {Array.from(new Set(videoResult.frames.map(({ device }) => device)))
                                .map((device) => device === 'webgpu' ? 'WebGPU' : 'WASM')
                                .join(' → ')}
                            </p>
                            <p>Video AI score cutoff: {(VIDEO_AI_SCORE_CUTOFF * 100).toFixed(0)}%</p>
                            <p>Temporal consistency: {videoResult.temporalConsistency.toFixed(1)}%</p>
                            <p>Metadata found: {videoResult.metadataFindings.length > 0
                              ? videoResult.metadataFindings.join(' · ')
                              : 'No supported metadata fields.'}</p>
                            {videoResult.aiProvenanceReasons.length > 0 && (
                              <p>AI provenance reason: {videoResult.aiProvenanceReasons.join('; ')}</p>
                            )}
                          </CollapsibleContent>
                        </Collapsible>
                      </motion.div>
                    )}

                    {/* Analyze button */}
                    {!isAnalyzing && !isAnalyzingVideo && !result && !videoResult && (
                      <>
                        <Button
                          variant="hero"
                          size="lg"
                          className="w-full"
                          onClick={isVideoUpload(file) ? analyzeVideo : analyzeFile}
                          disabled={isAnalyzing || isAnalyzingVideo}
                        >
                          Start Analysis
                        </Button>
                      </>
                    )}

                    {(result || videoResult) && (
                      <Button
                        variant="neon"
                        size="lg"
                        className="w-full"
                        onClick={clearFile}
                        disabled={isAnalyzing || isAnalyzingVideo}
                      >
                        ANALYZE ANOTHER FILE
                      </Button>
                    )}
                  </div>
                )}
              </TabsContent>

              <TabsContent value="text" className="space-y-6">
                <div className="space-y-2">
                  <label htmlFor="text-to-analyze" className="text-sm font-medium">
                    Text to analyze
                  </label>
                  <Textarea
                    id="text-to-analyze"
                    value={text}
                    onChange={(event) => {
                      setText(event.target.value);
                      setTextResult(null);
                    }}
                    maxLength={TEXT_MAX_LENGTH}
                    placeholder="Paste at least 50 characters of text here..."
                    className="min-h-[200px] resize-y"
                    disabled={isTextAnalyzing}
                    aria-describedby="text-analysis-hint text-character-count"
                  />
                  <div className="flex items-center justify-between text-sm">
                    <p id="text-analysis-hint" className="text-muted-foreground">
                      Enter {TEXT_MIN_LENGTH}–{TEXT_MAX_LENGTH} characters.
                    </p>
                    <span
                      id="text-character-count"
                      className={text.length > TEXT_MAX_LENGTH ? 'text-destructive' : 'text-muted-foreground'}
                      aria-live="polite"
                    >
                      {text.length} / {TEXT_MAX_LENGTH}
                    </span>
                  </div>
                </div>

                <Button
                  variant="hero"
                  size="lg"
                  className="w-full"
                  onClick={analyzeText}
                  disabled={isTextAnalyzing || text.length < TEXT_MIN_LENGTH}
                >
                  {isTextAnalyzing && <Loader2 className="animate-spin" />}
                  {isTextAnalyzing ? 'Loading model / analyzing text...' : 'Analyze Text'}
                </Button>

                {isTextAnalyzing && (
                  <p className="text-center text-sm text-muted-foreground" aria-live="polite">
                    Running text analysis locally in your browser. The first model load may take a while.
                  </p>
                )}

                {textResult && (
                  <motion.div
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="space-y-6"
                    aria-live="polite"
                  >
                    <div className={`rounded-xl border p-6 text-center ${
                      textVerdict.tone === 'ai'
                        ? 'border-destructive/50 bg-destructive/10'
                        : 'border-neon-green/50 bg-neon-green/10'
                    }`}>
                      <div className="flex flex-col items-center gap-2">
                        {textVerdict.tone === 'ai' ? (
                          <AlertTriangle className="h-12 w-12 text-destructive" />
                        ) : (
                          <CheckCircle className="h-12 w-12 text-neon-green" />
                        )}
                        <h3 className={`font-display text-3xl font-bold tracking-wide ${
                          textVerdict.tone === 'ai' ? 'text-destructive' : 'text-neon-green'
                        }`}>
                          {textVerdict.label}
                        </h3>
                        <p className="text-sm text-muted-foreground">
                          Confidence: {(textResult.confidence * 100).toFixed(0)}%
                        </p>
                        {textResult.source === 'heuristic' && (
                          <p className="text-xs font-medium text-amber-500">heuristic estimate</p>
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <MetricBar
                        label="AI Probability"
                        value={textResult.aiScore * 100}
                        verdict={textVerdict.tone}
                      />
                      <MetricBar
                        label="Sentence Variation"
                        value={textResult.sentenceVariation}
                        verdict={textVerdict.tone}
                      />
                    </div>

                    {textResult.source === 'model' ? (
                      <p className="break-all text-xs text-muted-foreground">
                        Model: <code>{textResult.modelId}</code>
                        {textResult.device && ` · Runtime: ${textResult.device === 'webgpu' ? 'WebGPU' : 'WASM'}`}
                        {' · '}
                        Decision cutoff: {(TEXT_AI_SCORE_CUTOFF * 100).toFixed(0)}%
                      </p>
                    ) : (
                      <div className="space-y-1 text-xs text-muted-foreground">
                        <p className="break-all">
                          Attempted models: <code>{TEXT_CLASSIFIER_MODEL_IDS.join(', ')}</code>
                        </p>
                        <p>Decision cutoff: {(TEXT_AI_SCORE_CUTOFF * 100).toFixed(0)}%</p>
                        {textResult.modelError && (
                          <p className="break-words">
                            Model loading error: {textResult.modelError}
                          </p>
                        )}
                      </div>
                    )}

                    <p className="text-xs text-muted-foreground">
                      AI estimate, not proof.
                    </p>
                  </motion.div>
                )}
              </TabsContent>
            </Tabs>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
