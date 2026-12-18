import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Flame,
  Menu,
  Moon,
  RefreshCw,
  SlidersHorizontal,
  Sun,
  Upload,
  X,
} from 'lucide-react';
import { fetchDefaultDataset, parseCsvText } from './data/csvLoader';
import { trainWorkforceModels } from './ml/mlPipeline';
import { AttritionSimulator } from './pages/AttritionSimulator';
import { ExecutiveDashboard } from './pages/ExecutiveDashboard';
import { PredictiveAnalytics } from './pages/PredictiveAnalytics';
import type { MLBundle, NavPage, ParsedDataset } from './types/workforce';

const THEME_STORAGE_KEY = 'forge_workforce_theme';

const NAV_ITEMS: Array<{
  id: NavPage;
  label: string;
  icon: React.FC<{ className?: string }>;
}> = [
  { id: 'dashboard', label: 'Executive Dashboard', icon: BarChart3 },
  { id: 'predictive', label: 'Predictive Analytics', icon: BrainCircuit },
  { id: 'simulator', label: 'Employee Attrition Simulator', icon: SlidersHorizontal },
];

export default function App() {
  const [activePage, setActivePage] = useState<NavPage>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [isDark, setIsDark] = useState<boolean>(() => {
    try {
      return localStorage.getItem(THEME_STORAGE_KEY) === 'dark';
    } catch {
      return false;
    }
  });

  const [dataset, setDataset] = useState<ParsedDataset | null>(null);
  const [mlBundle, setMlBundle] = useState<MLBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMessage, setLoadingMessage] = useState(
    'Loading Forge Oil & Gas dataset and training predictive models...',
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, isDark ? 'dark' : 'light');
    } catch {
      // Ignore storage errors
    }
  }, [isDark]);

  const runPipeline = useCallback(async (parsed: ParsedDataset) => {
    setLoadingMessage(
      `Training TensorFlow.js 30/60/90-day logistic models on ${parsed.eligible90Count} historical cohorts...`,
    );
    const bundle = await trainWorkforceModels(parsed);
    setDataset(parsed);
    setMlBundle(bundle);
  }, []);

  const loadDefault = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    setLoadingMessage('Loading Forge Oil & Gas dataset...');
    try {
      const parsed = await fetchDefaultDataset();
      await runPipeline(parsed);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [runPipeline]);

  useEffect(() => {
    void loadDefault();
  }, [loadDefault]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setLoading(true);
    setErrorMsg(null);
    setLoadingMessage(`Validating and parsing ${file.name}...`);
    try {
      const text = await file.text();
      const parsed = parseCsvText(text, file.name);
      await runPipeline(parsed);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const activeNavTitle =
    NAV_ITEMS.find((item) => item.id === activePage)?.label ?? 'Executive Dashboard';

  return (
    <div className="min-h-screen flex bg-[#F8F9FC] dark:bg-[#0E0E10] text-[#171717] dark:text-neutral-100">
      {/* Mobile Drawer Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Collapsible Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-50 h-screen flex flex-col border-r border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] transition-all duration-200 ${
          sidebarCollapsed ? 'lg:w-[76px]' : 'lg:w-64'
        } ${
          mobileMenuOpen ? 'translate-x-0 w-64' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        {/* Brand Header */}
        <div className="h-16 flex items-center justify-between px-4 border-b border-neutral-200 dark:border-neutral-800">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="w-9 h-9 rounded-lg bg-[#FF6B00] flex items-center justify-center text-white shrink-0">
              <Flame className="w-5 h-5" />
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="text-sm font-bold font-display tracking-tight text-neutral-900 dark:text-white truncate">
                  Forge Oil &amp; Gas
                </div>
                <div className="text-[11px] text-neutral-500 dark:text-neutral-400 truncate">
                  Workforce Intelligence
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-neutral-500 hover:bg-neutral-100 dark:hover:bg-neutral-800"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation Links (Strictly 3 items) */}
        <nav className="flex-1 p-3 space-y-1.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                title={sidebarCollapsed ? item.label : undefined}
                onClick={() => {
                  setActivePage(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#FFF0E5] text-[#FF6B00] dark:bg-[#FF6B00]/15 dark:text-[#FF8C42]'
                    : 'text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800/70 hover:text-neutral-900 dark:hover:text-white'
                } ${sidebarCollapsed ? 'justify-center' : ''}`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!sidebarCollapsed && (
                  <span className="truncate whitespace-nowrap">{item.label}</span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Footer Location + Collapse Toggle */}
        <div className="p-3 border-t border-neutral-200 dark:border-neutral-800 space-y-2">
          {!sidebarCollapsed && (
            <div className="px-2 py-1 text-[11px] text-neutral-500 dark:text-neutral-400 leading-snug">
              Calgary, Alberta, Canada · Synthetic Demo Dataset
            </div>
          )}
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden lg:flex w-full items-center justify-center gap-2 rounded-lg border border-neutral-200 dark:border-neutral-800 py-2 text-xs font-medium text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors cursor-pointer"
          >
            {sidebarCollapsed ? (
              <ChevronRight className="w-4 h-4" />
            ) : (
              <>
                <ChevronLeft className="w-4 h-4" />
                <span>Collapse Sidebar</span>
              </>
            )}
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Header */}
        <header className="sticky top-0 z-30 h-16 border-b border-neutral-200 dark:border-neutral-800 bg-white/95 dark:bg-[#171717]/95 backdrop-blur-xs px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-neutral-200 dark:border-neutral-800 text-neutral-700 dark:text-neutral-200"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="min-w-0">
              <h1 className="text-base sm:text-lg font-bold font-display text-neutral-900 dark:text-white truncate">
                {activeNavTitle}
              </h1>
              {dataset && (
                <p className="hidden sm:block text-xs text-neutral-500 dark:text-neutral-400 truncate tabular-nums">
                  Snapshot: 1 Dec 2026 · {dataset.historical.length} Historical ·{' '}
                  {dataset.current.length} Active · {dataset.recentExits.length} Recent Exits
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => void handleFileUpload(e)}
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 px-3 py-2 text-xs font-medium text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5 text-[#FF6B00]" />
              <span className="hidden sm:inline">Upload CSV</span>
            </button>

            <button
              type="button"
              onClick={() => void loadDefault()}
              disabled={loading}
              title="Reload default dataset and retrain models"
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 px-3 py-2 text-xs font-medium text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => setIsDark((d) => !d)}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              className="inline-flex items-center justify-center w-9 h-9 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors shrink-0 cursor-pointer"
            >
              {isDark ? <Sun className="w-4 h-4 text-[#FF8C42]" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 p-4 sm:p-6 max-w-[1600px] w-full mx-auto space-y-5">
          {/* Validation / Loading / Error Banners */}
          {errorMsg && (
            <div className="rounded-xl border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/30 p-4 flex items-start justify-between gap-3 text-sm text-red-900 dark:text-red-200">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-600 dark:text-red-400" />
                <div>
                  <p className="font-semibold">Dataset or Model Validation Error</p>
                  <p className="text-xs mt-0.5">{errorMsg}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setErrorMsg(null)}
                className="text-xs font-medium underline shrink-0 cursor-pointer"
              >
                Dismiss
              </button>
            </div>
          )}

          {dataset && (dataset.warnings.length > 0 || (mlBundle && mlBundle.warnings.length > 0)) && (
            <div className="rounded-xl border border-amber-300 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/20 px-4 py-3 text-xs text-amber-900 dark:text-amber-200">
              <span className="font-semibold">Data &amp; Horizon Notices: </span>
              {[...dataset.warnings, ...(mlBundle?.warnings ?? [])].join(' ')}
            </div>
          )}

          {loading || !dataset || !mlBundle ? (
            <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-10 text-center space-y-4">
              <div className="mx-auto w-10 h-10 rounded-full border-2 border-[#FF6B00] border-t-transparent animate-spin" />
              <div>
                <p className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
                  {loadingMessage}
                </p>
                <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-1">
                  Fitting chronological train/test splits and L2-regularized logistic models...
                </p>
              </div>
            </div>
          ) : (
            <>
              {activePage === 'dashboard' && (
                <ExecutiveDashboard
                  dataset={dataset}
                  mlBundle={mlBundle}
                  isDark={isDark}
                />
              )}
              {activePage === 'predictive' && (
                <PredictiveAnalytics
                  dataset={dataset}
                  mlBundle={mlBundle}
                  isDark={isDark}
                />
              )}
              {activePage === 'simulator' && (
                <AttritionSimulator dataset={dataset} mlBundle={mlBundle} />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
