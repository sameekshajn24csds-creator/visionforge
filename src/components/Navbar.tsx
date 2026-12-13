import { motion } from 'framer-motion';
import { Shield, Menu, X, LogOut, History, User } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useState, type MouseEvent } from 'react';
import { useAuth } from '@/hooks/useAuth';
import { Link, useNavigate } from 'react-router-dom';
import { scrollToAnalyzer } from '@/lib/scrollToAnalyzer';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';

export function Navbar() {
  const [isOpen, setIsOpen] = useState(false);
  const { user, signOut } = useAuth();
  const navigate = useNavigate();

  const handleSignOut = async () => {
    await signOut();
    navigate('/');
  };

  const handleAnalyzerClick = (event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    setIsOpen(false);
    scrollToAnalyzer();
  };

  return (
    <motion.nav
      initial={{ opacity: 0, y: -20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6 }}
      className="fixed top-0 left-0 right-0 z-50"
    >
      <div className="mx-4 mt-4">
        <div className="glass-card px-6 py-4 flex items-center justify-between">
          {/* Logo */}
          <Link to="/" className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-primary/10 flex items-center justify-center neon-border">
              <Shield className="w-5 h-5 text-primary" />
            </div>
            <span className="font-display text-lg font-bold hidden sm:block">
              DEEPFAKE<span className="text-primary">AI</span>
            </span>
          </Link>

          {/* Desktop Nav */}
          <div className="hidden md:flex items-center gap-8">
            <a href="#analyzer" onClick={handleAnalyzerClick} className="text-sm text-muted-foreground hover:text-primary transition-colors">
              Analyzer
            </a>
            <a href="#how-it-works" className="text-sm text-muted-foreground hover:text-primary transition-colors">
              How It Works
            </a>
            <a href="#technology" className="text-sm text-muted-foreground hover:text-primary transition-colors">
              Technology
            </a>
            
            {user ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="glass" size="sm" className="gap-2">
                    <User className="w-4 h-4" />
                    Account
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-48">
                  <DropdownMenuItem onClick={() => navigate('/history')} className="cursor-pointer">
                    <History className="w-4 h-4 mr-2" />
                    Analysis History
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem onClick={handleSignOut} className="cursor-pointer text-destructive">
                    <LogOut className="w-4 h-4 mr-2" />
                    Sign Out
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            ) : (
              <Button variant="neon" size="sm" onClick={scrollToAnalyzer}>
                Get Started
              </Button>
            )}
          </div>

          {/* Mobile menu button */}
          <button
            onClick={() => setIsOpen(!isOpen)}
            className="md:hidden p-2 rounded-lg hover:bg-secondary transition-colors"
          >
            {isOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {/* Mobile Nav */}
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-card mt-2 p-4 md:hidden"
          >
            <div className="flex flex-col gap-4">
              <a href="#analyzer" onClick={handleAnalyzerClick} className="text-sm text-muted-foreground hover:text-primary transition-colors py-2">
                Analyzer
              </a>
              <a href="#how-it-works" className="text-sm text-muted-foreground hover:text-primary transition-colors py-2">
                How It Works
              </a>
              <a href="#technology" className="text-sm text-muted-foreground hover:text-primary transition-colors py-2">
                Technology
              </a>
              
              {user ? (
                <>
                  <Button variant="glass" size="sm" className="w-full justify-start" onClick={() => navigate('/history')}>
                    <History className="w-4 h-4 mr-2" />
                    Analysis History
                  </Button>
                  <Button variant="ghost" size="sm" className="w-full justify-start text-destructive" onClick={handleSignOut}>
                    <LogOut className="w-4 h-4 mr-2" />
                    Sign Out
                  </Button>
                </>
              ) : (
                <Button variant="neon" size="sm" className="w-full" onClick={scrollToAnalyzer}>
                  Get Started
                </Button>
              )}
            </div>
          </motion.div>
        )}
      </div>
    </motion.nav>
  );
}
