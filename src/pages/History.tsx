import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { Shield, ArrowLeft, AlertTriangle, CheckCircle, Trash2, Loader2, FileVideo, FileImage } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useAuth } from '@/hooks/useAuth';
import { useNavigate, Link } from 'react-router-dom';
import { supabase } from '@/integrations/supabase/client';
import { toast } from 'sonner';
import { format } from 'date-fns';

type AnalysisRecord = {
  id: string;
  file_name: string;
  file_type: string;
  file_size: number | null;
  is_deepfake: boolean;
  confidence: number;
  face_manipulation: number | null;
  temporal_consistency: number | null;
  artifact_detection: number | null;
  audio_sync: number | null;
  analyzed_at: string;
};

export default function History() {
  const [analyses, setAnalyses] = useState<AnalysisRecord[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  
  const { user, isLoading: authLoading } = useAuth();
  const navigate = useNavigate();

  useEffect(() => {
    if (!authLoading && !user) {
      navigate('/auth');
    }
  }, [user, authLoading, navigate]);

  useEffect(() => {
    if (user) {
      fetchHistory();
    }
  }, [user]);

  const fetchHistory = async () => {
    setIsLoading(true);
    const { data, error } = await supabase
      .from('analysis_history')
      .select('*')
      .order('analyzed_at', { ascending: false });

    if (error) {
      toast.error('Failed to load history');
    } else {
      setAnalyses(data || []);
    }
    setIsLoading(false);
  };

  const deleteAnalysis = async (id: string) => {
    setDeletingId(id);
    const { error } = await supabase
      .from('analysis_history')
      .delete()
      .eq('id', id);

    if (error) {
      toast.error('Failed to delete analysis');
    } else {
      setAnalyses((prev) => prev.filter((a) => a.id !== id));
      toast.success('Analysis deleted');
    }
    setDeletingId(null);
  };

  if (authLoading || isLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary" />
      </div>
    );
  }

  return (
    <div className="min-h-screen relative overflow-hidden">
      {/* Background effects */}
      <div className="absolute inset-0 grid-pattern opacity-20" />
      <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-primary/10 rounded-full blur-3xl" />
      
      <div className="container mx-auto px-4 py-8 relative">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <Link 
            to="/" 
            className="inline-flex items-center gap-2 text-muted-foreground hover:text-primary transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            Back to home
          </Link>
          
          <Link to="/" className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-primary/10 flex items-center justify-center neon-border">
              <Shield className="w-5 h-5 text-primary" />
            </div>
            <span className="font-display text-lg font-bold hidden sm:block">
              DEEPFAKE<span className="text-primary">AI</span>
            </span>
          </Link>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <h1 className="font-display text-3xl md:text-4xl font-bold mb-2">
            Analysis <span className="text-gradient">History</span>
          </h1>
          <p className="text-muted-foreground mb-8">
            View your past deepfake analysis results
          </p>

          {analyses.length === 0 ? (
            <div className="glass-card p-12 text-center">
              <FileVideo className="w-16 h-16 text-muted-foreground mx-auto mb-4" />
              <h3 className="font-display text-xl font-semibold mb-2">No analyses yet</h3>
              <p className="text-muted-foreground mb-6">
                Start analyzing media to see your history here
              </p>
              <Button variant="neon" onClick={() => navigate('/')}>
                Analyze Media
              </Button>
            </div>
          ) : (
            <div className="space-y-4">
              {analyses.map((analysis) => (
                <motion.div
                  key={analysis.id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="glass-card p-6"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex items-start gap-4">
                      <div className={`w-12 h-12 rounded-lg flex items-center justify-center ${analysis.is_deepfake ? 'bg-destructive/20' : 'bg-neon-green/20'}`}>
                        {analysis.is_deepfake ? (
                          <AlertTriangle className="w-6 h-6 text-destructive" />
                        ) : (
                          <CheckCircle className="w-6 h-6 text-neon-green" />
                        )}
                      </div>
                      
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 mb-1">
                          {analysis.file_type.startsWith('video/') ? (
                            <FileVideo className="w-4 h-4 text-muted-foreground" />
                          ) : (
                            <FileImage className="w-4 h-4 text-muted-foreground" />
                          )}
                          <h3 className="font-semibold truncate">{analysis.file_name}</h3>
                        </div>
                        
                        <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted-foreground">
                          <span>
                            {format(new Date(analysis.analyzed_at), 'MMM d, yyyy h:mm a')}
                          </span>
                          <span className={analysis.is_deepfake ? 'text-destructive' : 'text-neon-green'}>
                            {analysis.is_deepfake ? 'Deepfake Detected' : 'Authentic'}
                          </span>
                          <span>Confidence: {Number(analysis.confidence).toFixed(1)}%</span>
                        </div>
                      </div>
                    </div>

                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={() => deleteAnalysis(analysis.id)}
                      disabled={deletingId === analysis.id}
                      className="text-muted-foreground hover:text-destructive"
                    >
                      {deletingId === analysis.id ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Trash2 className="w-4 h-4" />
                      )}
                    </Button>
                  </div>

                  {/* Metrics */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-4 pt-4 border-t border-border/50">
                    {analysis.face_manipulation !== null && (
                      <div className="text-center">
                        <p className="text-xs text-muted-foreground mb-1">Face Manipulation</p>
                        <p className="font-display font-semibold">{Number(analysis.face_manipulation).toFixed(0)}%</p>
                      </div>
                    )}
                    {analysis.temporal_consistency !== null && (
                      <div className="text-center">
                        <p className="text-xs text-muted-foreground mb-1">Temporal Consistency</p>
                        <p className="font-display font-semibold">{Number(analysis.temporal_consistency).toFixed(0)}%</p>
                      </div>
                    )}
                    {analysis.artifact_detection !== null && (
                      <div className="text-center">
                        <p className="text-xs text-muted-foreground mb-1">Artifact Detection</p>
                        <p className="font-display font-semibold">{Number(analysis.artifact_detection).toFixed(0)}%</p>
                      </div>
                    )}
                    {analysis.audio_sync !== null && (
                      <div className="text-center">
                        <p className="text-xs text-muted-foreground mb-1">Audio Sync</p>
                        <p className="font-display font-semibold">{Number(analysis.audio_sync).toFixed(0)}%</p>
                      </div>
                    )}
                  </div>
                </motion.div>
              ))}
            </div>
          )}
        </motion.div>
      </div>
    </div>
  );
}
