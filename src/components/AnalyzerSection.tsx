import { useState, useCallback } from 'react';
import { motion } from 'framer-motion';
import { Upload, FileVideo, FileImage, X, Loader2, AlertTriangle, CheckCircle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { toast } from 'sonner';
import { useAuth } from '@/hooks/useAuth';
import { supabase } from '@/integrations/supabase/client';
import { useNavigate } from 'react-router-dom';

type AnalysisResult = {
  confidence: number;
  isDeepfake: boolean;
  details: {
    faceManipulation: number;
    audioSync: number;
    temporalConsistency: number;
    artifactDetection: number;
  };
};

export function AnalyzerSection() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  
  const { user } = useAuth();
  const navigate = useNavigate();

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
    setProgress(0);
  };

  const saveAnalysisToHistory = async (analysisResult: AnalysisResult) => {
    if (!user || !file) return;

    const { error } = await supabase.from('analysis_history').insert({
      user_id: user.id,
      file_name: file.name,
      file_type: file.type,
      file_size: file.size,
      is_deepfake: analysisResult.isDeepfake,
      confidence: analysisResult.confidence,
      face_manipulation: analysisResult.details.faceManipulation,
      temporal_consistency: analysisResult.details.temporalConsistency,
      artifact_detection: analysisResult.details.artifactDetection,
      audio_sync: analysisResult.details.audioSync,
    });

    if (error) {
      console.error('Failed to save analysis:', error);
    }
  };

  const analyzeFile = async () => {
    if (!file) return;
    
    setIsAnalyzing(true);
    setProgress(0);

    // Simulated analysis - Replace with actual API call to your model
    const interval = setInterval(() => {
      setProgress(prev => {
        if (prev >= 100) {
          clearInterval(interval);
          return 100;
        }
        return prev + Math.random() * 15;
      });
    }, 200);

    // Simulate API response
    setTimeout(async () => {
      clearInterval(interval);
      setProgress(100);
      setIsAnalyzing(false);
      
      // Mock result - Replace with actual model response
      const analysisResult: AnalysisResult = {
        confidence: Math.random() * 100,
        isDeepfake: Math.random() > 0.5,
        details: {
          faceManipulation: Math.random() * 100,
          audioSync: Math.random() * 100,
          temporalConsistency: Math.random() * 100,
          artifactDetection: Math.random() * 100,
        },
      };
      
      setResult(analysisResult);
      
      // Save to history if user is logged in
      if (user) {
        await saveAnalysisToHistory(analysisResult);
      }
      
      toast.success('Analysis complete!');
    }, 3000);
  };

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
            Upload your video or image to detect potential deepfake manipulation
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

                {/* Analysis progress */}
                {isAnalyzing && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between text-sm">
                      <span className="flex items-center gap-2">
                        <Loader2 className="w-4 h-4 animate-spin text-primary" />
                        Analyzing...
                      </span>
                      <span className="text-muted-foreground">{Math.round(progress)}%</span>
                    </div>
                    <Progress value={progress} className="h-2" />
                  </div>
                )}

                {/* Results */}
                {result && !isAnalyzing && (
                  <motion.div
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    className="space-y-6"
                  >
                    {/* Main verdict */}
                    <div className={`p-6 rounded-xl border ${result.isDeepfake ? 'border-destructive/50 bg-destructive/10' : 'border-neon-green/50 bg-neon-green/10'}`}>
                      <div className="flex items-center gap-4">
                        {result.isDeepfake ? (
                          <AlertTriangle className="w-12 h-12 text-destructive" />
                        ) : (
                          <CheckCircle className="w-12 h-12 text-neon-green" />
                        )}
                        <div>
                          <h3 className="font-display text-2xl font-bold">
                            {result.isDeepfake ? 'DEEPFAKE DETECTED' : 'AUTHENTIC'}
                          </h3>
                          <p className="text-muted-foreground">
                            Confidence: {result.confidence.toFixed(1)}%
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Detailed metrics */}
                    <div className="grid grid-cols-2 gap-4">
                      {Object.entries(result.details).map(([key, value]) => (
                        <div key={key} className="p-4 rounded-lg bg-secondary/50">
                          <p className="text-sm text-muted-foreground mb-2 capitalize">
                            {key.replace(/([A-Z])/g, ' $1').trim()}
                          </p>
                          <div className="flex items-center gap-3">
                            <Progress value={value} className="h-2 flex-1" />
                            <span className="text-sm font-medium w-12">{value.toFixed(0)}%</span>
                          </div>
                        </div>
                      ))}
                    </div>
                    
                    {user && (
                      <p className="text-sm text-center text-muted-foreground">
                        ✓ Analysis saved to your history
                      </p>
                    )}
                  </motion.div>
                )}

                {/* Analyze button */}
                {!isAnalyzing && !result && (
                  <Button
                    variant="hero"
                    size="lg"
                    className="w-full"
                    onClick={analyzeFile}
                  >
                    Start Analysis
                  </Button>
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
          </motion.div>
        </div>
      </div>
    </section>
  );
}
