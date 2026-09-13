import { motion } from 'framer-motion';
import { Upload, Cpu, BarChart3, Shield } from 'lucide-react';

const steps = [
  {
    icon: Upload,
    title: 'Upload Media',
    description: 'Drop your video or image file into the analyzer. We support all major formats.',
  },
  {
    icon: Cpu,
    title: 'AI Processing',
    description: 'Our advanced AI model analyzes the media using neural network detection.',
  },
  {
    icon: BarChart3,
    title: 'Analysis Report',
    description: 'Get detailed metrics on face manipulation, temporal consistency, and artifacts.',
  },
  {
    icon: Shield,
    title: 'Verification',
    description: 'Receive a confidence score and verdict on media authenticity.',
  },
];

export function HowItWorksSection() {
  return (
    <section className="py-24 relative">
      <div className="absolute inset-0 grid-pattern opacity-30" />
      
      <div className="container mx-auto px-4 relative">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <h2 className="font-display text-4xl md:text-5xl font-bold mb-4">
            HOW IT <span className="text-gradient">WORKS</span>
          </h2>
          <p className="text-muted-foreground text-lg max-w-xl mx-auto">
            Four simple steps to detect deepfakes with our advanced AI technology
          </p>
        </motion.div>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
          {steps.map((step, index) => (
            <motion.div
              key={step.title}
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.6, delay: index * 0.1 }}
              className="relative group"
            >
              <div className="glass-card p-6 h-full neon-border hover:shadow-[0_0_30px_hsl(var(--primary)/0.3)] transition-all duration-300">
                {/* Step number */}
                <div className="absolute -top-3 -left-3 w-8 h-8 rounded-full bg-primary flex items-center justify-center font-display text-sm font-bold text-primary-foreground">
                  {index + 1}
                </div>
                
                {/* Icon */}
                <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center mb-4 group-hover:bg-primary/20 transition-colors">
                  <step.icon className="w-7 h-7 text-primary" />
                </div>
                
                <h3 className="font-display text-xl font-semibold mb-2">{step.title}</h3>
                <p className="text-muted-foreground text-sm">{step.description}</p>
              </div>

              {/* Connector line */}
              {index < steps.length - 1 && (
                <div className="hidden lg:block absolute top-1/2 -right-3 w-6 h-0.5 bg-gradient-to-r from-primary/50 to-transparent" />
              )}
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}
