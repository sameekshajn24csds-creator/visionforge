import { motion } from 'framer-motion';
import { Shield, Zap, Lock, BarChart3, Cpu, Eye } from 'lucide-react';

const features = [
  {
    icon: Cpu,
    title: 'Advanced AI Detection',
    description: 'State-of-the-art neural networks trained on millions of samples.',
  },
  {
    icon: Zap,
    title: 'Real-Time Analysis',
    description: 'Get results in seconds with our optimized processing pipeline.',
  },
  {
    icon: Lock,
    title: 'Secure & Private',
    description: 'Your files are encrypted and deleted after analysis.',
  },
  {
    icon: BarChart3,
    title: 'Detailed Reports',
    description: 'Comprehensive breakdown of detection metrics and confidence scores.',
  },
];

export function IntegrationSection() {
  return (
    <section className="py-24 relative overflow-hidden">
      <div className="absolute top-0 right-0 w-1/2 h-full bg-gradient-to-l from-primary/5 to-transparent" />
      
      <div className="container mx-auto px-4 relative">
        <div className="grid lg:grid-cols-2 gap-16 items-center">
          {/* Left - Content */}
          <motion.div
            initial={{ opacity: 0, x: -30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6 }}
          >
            <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-accent/30 bg-accent/10 text-accent text-sm font-medium mb-6">
              <Shield className="w-4 h-4" />
              Enterprise Ready
            </span>
            
            <h2 className="font-display text-4xl md:text-5xl font-bold mb-6">
              POWERED BY <span className="text-gradient">CUTTING-EDGE AI</span>
            </h2>
            
            <p className="text-muted-foreground text-lg mb-8">
              Our proprietary deepfake detection model is continuously trained on the latest 
              manipulation techniques, ensuring you stay ahead of evolving threats.
            </p>

            <div className="grid sm:grid-cols-2 gap-4 mb-8">
              {features.map((feature, index) => (
                <motion.div
                  key={feature.title}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.4, delay: index * 0.1 }}
                  className="flex items-start gap-3"
                >
                  <div className="w-10 h-10 rounded-lg bg-secondary flex items-center justify-center shrink-0">
                    <feature.icon className="w-5 h-5 text-primary" />
                  </div>
                  <div>
                    <h4 className="font-semibold text-sm mb-1">{feature.title}</h4>
                    <p className="text-muted-foreground text-xs">{feature.description}</p>
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Right - Visual */}
          <motion.div
            initial={{ opacity: 0, x: 30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6, delay: 0.2 }}
          >
            <div className="glass-card p-8 neon-border">
              <div className="flex items-center justify-center mb-6">
                <div className="w-24 h-24 rounded-full bg-primary/20 flex items-center justify-center relative">
                  <Eye className="w-12 h-12 text-primary" />
                  <div className="absolute inset-0 rounded-full border-2 border-primary/50 animate-ping" />
                </div>
              </div>
              
              <div className="space-y-4">
                <div className="flex items-center justify-between p-3 rounded-lg bg-secondary/50">
                  <span className="text-sm text-muted-foreground">Detection Accuracy</span>
                  <span className="font-display font-bold text-primary">99.2%</span>
                </div>
                <div className="flex items-center justify-between p-3 rounded-lg bg-secondary/50">
                  <span className="text-sm text-muted-foreground">Average Processing Time</span>
                  <span className="font-display font-bold text-accent">&lt; 5 sec</span>
                </div>
                <div className="flex items-center justify-between p-3 rounded-lg bg-secondary/50">
                  <span className="text-sm text-muted-foreground">Supported Formats</span>
                  <span className="font-display font-bold text-neon-green">20+</span>
                </div>
                <div className="flex items-center justify-between p-3 rounded-lg bg-secondary/50">
                  <span className="text-sm text-muted-foreground">Daily Scans Capacity</span>
                  <span className="font-display font-bold text-primary">Unlimited</span>
                </div>
              </div>
            </div>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
