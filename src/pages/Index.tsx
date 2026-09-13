import { Navbar } from '@/components/Navbar';
import { HeroSection } from '@/components/HeroSection';
import { AnalyzerSection } from '@/components/AnalyzerSection';
import { HowItWorksSection } from '@/components/HowItWorksSection';
import { IntegrationSection } from '@/components/IntegrationSection';
import { Footer } from '@/components/Footer';
import { Helmet } from 'react-helmet-async';

const Index = () => {
  return (
    <>
      <Helmet>
        <title>Deepfake Analyzer - AI-Powered Media Authentication</title>
        <meta name="description" content="Detect manipulated media with cutting-edge AI. Upload videos or images and get instant deepfake analysis powered by custom machine learning models." />
      </Helmet>
      
      <div className="min-h-screen bg-background">
        <Navbar />
        <main>
          <HeroSection />
          <div id="analyzer">
            <AnalyzerSection />
          </div>
          <div id="how-it-works">
            <HowItWorksSection />
          </div>
          <div id="api">
            <IntegrationSection />
          </div>
        </main>
        <Footer />
      </div>
    </>
  );
};

export default Index;
