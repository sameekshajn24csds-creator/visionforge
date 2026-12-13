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
import { parse as parseExif } from 'exifr';
import {
  classifyImageInWorker,
  preloadImageClassifier,
  type ClassificationFailure,
  type ClassificationResult,
} from '@/lib/imageClassifierWorker';
import { mapModelLabelToClass } from '@/lib/imageClassifierConfig';

const TEXT_MIN_LENGTH = 50;
const TEXT_MAX_LENGTH = 5000;
const SINGLE_MODEL_AI_THRESHOLD = 0.7;
const AVERAGE_AI_THRESHOLD = 0.5;

type CameraMetadataStatus = 'found' | 'missing' | 'unavailable';
type AnalysisStep = 'idle' | 'loading-model' | 'classifying';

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
};

type TextAnalysisResult = {
  verdict: 'human' | 'ai' | 'uncertain';
  confidence: number;
  reasons: string[];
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

async function readCameraMetadata(file: File): Promise<CameraMetadataStatus> {
  try {
    const metadata: unknown = await parseExif(file, ['Make', 'Model']);
    if (!metadata || typeof metadata !== 'object') return 'missing';

    const { Make, Model } = metadata as { Make?: unknown; Model?: unknown };
    const hasCameraIdentity = [Make, Model].some(
      (value) => typeof value === 'string' && value.trim().length > 0,
    );
    return hasCameraIdentity ? 'found' : 'missing';
  } catch (error) {
    console.error('Could not read image EXIF metadata:', error);
    return 'unavailable';
  }
}

export function AnalyzerSection() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState<AnalysisStep>('idle');
  const [modelState, setModelState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isDebugPanelOpen, setIsDebugPanelOpen] = useState(false);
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
    preloadImageClassifier()
      .then(() => {
        if (active) setModelState('ready');
      })
      .catch((error: unknown) => {
        console.error('Could not preload the image classification model:', error);
        if (active) setModelState('error');
      });

    return () => {
      active = false;
    };
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && (droppedFile.type.startsWith('video/') || droppedFile.type.startsWith('image/'))) {
      setFile(droppedFile);
      setPreview(URL.createObjectURL(droppedFile));
      setResult(null);
    } else {
      toast.error('Please upload a video or image file');
    }
  }, []);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreview(URL.createObjectURL(selectedFile));
      setResult(null);
    }
  };

  const clearFile = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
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
      const [classifications, cameraMetadata] = await Promise.all([
        classifyImageInWorker(file),
        readCameraMetadata(file),
      ]);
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

      const aiScore = models.reduce((total, model) => total + model.aiScore, 0) / models.length;
      const realScore = models.reduce((total, model) => total + model.realScore, 0) / models.length;
      const verdict = models.some(({ aiScore: score }) => score >= SINGLE_MODEL_AI_THRESHOLD)
        || aiScore >= AVERAGE_AI_THRESHOLD
        ? 'ai'
        : 'real';
      const confidence = verdict === 'ai'
        ? Math.max(aiScore, ...models.map(({ aiScore: score }) => score))
        : realScore;
      const data: AnalysisResult = {
        models,
        failures,
        verdict,
        confidence,
        aiScore,
        realScore,
        analysisTime: performance.now() - analysisStartedAt,
        cameraMetadata,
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
      const { data, error } = await supabase.functions.invoke<TextAnalysisResult>('analyze-text', {
        body: { text },
      });

      if (error) {
        console.error('Text analysis failed:', error);
        toast.error(`Text analysis failed: ${error.message}`);
        return;
      }

      if (!data) {
        console.error('Text analysis returned no result');
        toast.error('Text analysis returned no result. Please try again.');
        return;
      }

      setTextResult(data);
    } catch (error) {
      console.error('Text analysis request failed:', error);
      toast.error('Could not reach the text analysis service. Please try again.');
    } finally {
      setIsTextAnalyzing(false);
    }
  };

  const textVerdict = textResult?.verdict === 'ai'
    ? { label: 'Likely AI-generated', className: 'border-destructive/50 bg-destructive/10 text-destructive' }
    : textResult?.verdict === 'human'
      ? { label: 'Likely human-written', className: 'border-neon-green/50 bg-neon-green/10 text-neon-green' }
      : { label: 'Uncertain', className: 'border-primary/50 bg-primary/10 text-primary' };

  return (
    <section id="analyzer" className="py-24 relative">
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
                    <input
                      id="file-input"
                      type="file"
                      accept="video/*,image/*"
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
                      {file.type.startsWith('video/') ? (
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
                              ? 'Loading and warming the full-precision model in your browser.'
                              : 'Running the model locally in your browser.'}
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
                        <div className={`rounded-xl border p-6 ${
                          result.verdict === 'ai'
                            ? 'border-destructive/50 bg-destructive/10'
                            : 'border-neon-green/50 bg-neon-green/10'
                        }`}>
                          <div className="flex items-center gap-4">
                            {result.verdict === 'ai' ? (
                              <AlertTriangle className="h-12 w-12 shrink-0 text-destructive" />
                            ) : (
                              <CheckCircle className="h-12 w-12 shrink-0 text-neon-green" />
                            )}
                            <h3 className="font-display text-2xl font-bold">
                              {result.verdict === 'ai'
                                ? `AI-GENERATED (${(result.confidence * 100).toFixed(0)}%)`
                                : `REAL (${(result.realScore * 100).toFixed(0)}%)`}
                            </h3>
                          </div>
                        </div>

                        <div className="space-y-1 break-words text-xs text-muted-foreground">
                          {result.models.map((model) => (
                            <p key={model.modelId}>
                              <span className="font-medium">{model.name}</span>
                              {' '}
                              <code>{model.modelId}</code>
                              {' · '}
                              {model.predictions
                                .map(({ label, score }) => `${label}: ${score.toFixed(2)}`)
                                .join(' | ')}
                            </p>
                          ))}
                          {result.failures.map((failure) => (
                            <p key={failure.modelId}>
                              <span className="font-medium">{failure.name}</span>
                              {`: unavailable - ${failure.error}`}
                            </p>
                          ))}
                        </div>

                        <div className="space-y-2">
                          <div className="flex items-center justify-between text-sm">
                            <span className="font-medium">Ensemble confidence</span>
                            <span className="text-muted-foreground">
                              {(result.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                          <Progress value={result.confidence * 100} className="h-2" />
                          <p className="text-xs text-muted-foreground">
                            AI score: {(result.aiScore * 100).toFixed(1)}% · Real score: {(result.realScore * 100).toFixed(1)}%
                          </p>
                        </div>

                        <p className="text-xs text-muted-foreground">
                          {result.cameraMetadata === 'found'
                            ? 'Camera metadata found (supports authentic)'
                            : result.cameraMetadata === 'missing'
                              ? 'No camera metadata (common for screenshots and AI images)'
                              : 'Camera metadata could not be read.'}
                        </p>
                        <p className="text-xs text-muted-foreground">
                          Analyzed in {(result.analysisTime / 1000).toFixed(1)}s
                        </p>
                        <p className="text-xs text-muted-foreground">AI estimate, not proof.</p>
                        <Collapsible
                          open={isDebugPanelOpen}
                          onOpenChange={setIsDebugPanelOpen}
                          className="rounded-md border border-border/60"
                        >
                          <CollapsibleTrigger className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium text-muted-foreground">
                            Model debug
                            <ChevronDown className={`h-4 w-4 transition-transform ${isDebugPanelOpen ? 'rotate-180' : ''}`} />
                          </CollapsibleTrigger>
                          <CollapsibleContent className="space-y-2 border-t border-border/60 px-3 py-3 text-xs">
                            {result.models.map((model) => (
                              <div key={model.modelId} className="space-y-1">
                                <p className="font-medium">{model.name}</p>
                                <p>
                                  Model ID: <code className="break-all">{model.modelId}</code>
                                </p>
                                <p>
                                  Runtime: {model.device === 'webgpu' ? 'WebGPU' : 'WASM'} · {model.dtype}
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

                    {/* Analyze button */}
                    {!isAnalyzing && !result && (
                      <>
                        <Button
                          variant="hero"
                          size="lg"
                          className="w-full"
                          onClick={analyzeFile}
                          disabled={!file.type.startsWith('image/')}
                        >
                          Start Analysis
                        </Button>
                        {!file.type.startsWith('image/') && (
                          <p className="text-sm text-center text-muted-foreground">
                            The current Hugging Face model supports images, not videos.
                          </p>
                        )}
                      </>
                    )}

                    {result && (
                      <Button
                        variant="neon"
                        size="lg"
                        className="w-full"
                        onClick={clearFile}
                      >
                        Analyze Another File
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
                  {isTextAnalyzing ? 'Analyzing text...' : 'Analyze Text'}
                </Button>

                {textResult && (
                  <motion.div
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="rounded-xl border border-border/50 bg-secondary/30 p-6 space-y-6"
                    aria-live="polite"
                  >
                    <div className={`rounded-lg border p-4 ${textVerdict.className}`}>
                      <h3 className="font-display text-xl font-bold">{textVerdict.label}</h3>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-sm">
                        <span className="font-medium">Confidence</span>
                        <span className="text-muted-foreground">
                          {(textResult.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress value={textResult.confidence * 100} className="h-2" />
                    </div>

                    <div className="space-y-3">
                      <h4 className="font-semibold">Reasons</h4>
                      {textResult.reasons.length > 0 ? (
                        <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
                          {textResult.reasons.map((reason, index) => (
                            <li key={`${index}-${reason}`}>{reason}</li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-sm text-muted-foreground">No reasons were provided.</p>
                      )}
                    </div>

                    <p className="text-xs text-muted-foreground">
                      AI-text detection is an estimate and may be incorrect.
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
