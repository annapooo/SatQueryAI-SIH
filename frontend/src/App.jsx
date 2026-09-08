import React, { useState, useEffect } from 'react';
import { apiService } from './services/api';
import {
  Satellite,
  Activity,
  Layers,
  Sparkles,
  Cpu,
  Clock,
  CheckCircle2,
  AlertCircle,
  ArrowRight,
  Radio,
  FileSearch,
  GitCompare,
  Zap
} from 'lucide-react';

function App() {
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState(null);
  const [tools, setTools] = useState([]);
  const [query, setQuery] = useState('');
  const [selectedPreset, setSelectedPreset] = useState(null);
  const [activeTab, setActiveTab] = useState('overview');

  const presets = [
    {
      id: 'vqa',
      title: 'Remote-Sensing VQA',
      icon: FileSearch,
      tag: 'Single Optical',
      color: 'from-blue-500/20 to-cyan-500/20 border-cyan-500/30 text-cyan-400',
      badge: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30',
      query: 'Count the number of industrial storage tanks and describe surrounding vegetation health.',
      desc: 'Answers natural language questions about land cover, infrastructure, counts, and spatial patterns.'
    },
    {
      id: 'change',
      title: 'Bi-Temporal Change Detection',
      icon: GitCompare,
      tag: 'T1 + T2 Temporal Pair',
      color: 'from-emerald-500/20 to-teal-500/20 border-emerald-500/30 text-emerald-400',
      badge: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30',
      query: 'Identify newly constructed roads and urbanization between Time 1 and Time 2 images.',
      desc: 'Detects structural, vegetative, and surface changes across calibrated multi-epoch imagery.'
    },
    {
      id: 'optical_sar',
      title: 'Optical + SAR Fusion',
      icon: Radio,
      tag: 'Multimodal Fusion',
      color: 'from-purple-500/20 to-indigo-500/20 border-purple-500/30 text-purple-400',
      badge: 'bg-purple-500/10 text-purple-400 border-purple-500/30',
      query: 'Penetrate cloud layer with SAR backscatter to pinpoint maritime vessels while using optical for coastline context.',
      desc: 'Fuses all-weather radar penetration with high-resolution multi-spectral context.'
    }
  ];

  const checkBackendHealth = async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await apiService.getHealth();
      setHealth(data);
      const modelData = await apiService.getModelsAndTools();
      if (modelData?.tools) {
        setTools(modelData.tools);
      }
    } catch (err) {
      console.error('Health check failed:', err);
      setHealthError(err.message || 'Could not connect to backend');
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  };

  useEffect(() => {
    checkBackendHealth();
  }, []);

  return (
    <div className="min-h-screen bg-[#070a13] text-slate-100 flex flex-col font-sans">
      {/* Top Navigation */}
      <header className="border-b border-slate-800/80 bg-[#0c1220]/80 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 ring-1 ring-white/20">
              <Satellite className="h-5 w-5 text-white animate-pulse" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-bold text-lg bg-gradient-to-r from-white via-slate-100 to-cyan-200 bg-clip-text text-transparent">
                  SatQuery AI
                </span>
                <span className="text-[10px] uppercase tracking-wider font-semibold px-2 py-0.5 rounded bg-cyan-950/60 text-cyan-400 border border-cyan-800/50">
                  MVP v0.1.0
                </span>
              </div>
              <p className="text-xs text-slate-400 hidden sm:block">
                Agentic Remote-Sensing Vision-Language Assistant
              </p>
            </div>
          </div>

          {/* Backend Health Badge */}
          <div className="flex items-center space-x-3">
            <button
              onClick={checkBackendHealth}
              title="Click to re-check backend status"
              className="flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium border transition-all duration-200 bg-slate-900/60 hover:bg-slate-800"
            >
              {healthLoading ? (
                <div className="flex items-center space-x-2 text-amber-400">
                  <Activity className="h-3.5 w-3.5 animate-spin" />
                  <span>Connecting...</span>
                </div>
              ) : health ? (
                <div className="flex items-center space-x-2 text-emerald-400">
                  <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                  </span>
                  <span>Backend Live (v{health.version})</span>
                </div>
              ) : (
                <div className="flex items-center space-x-2 text-rose-400">
                  <AlertCircle className="h-3.5 w-3.5" />
                  <span>Backend Offline</span>
                </div>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {/* Hero Section */}
        <section className="text-center py-6 space-y-4">
          <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-slate-900/80 border border-slate-700/60 text-xs text-slate-300 shadow-inner">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            <span>Single Orchestrator Agentic Architecture • No LangChain / LangGraph</span>
          </div>

          <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-white max-w-3xl mx-auto leading-tight">
            Earth Observation Intelligence via{' '}
            <span className="bg-gradient-to-r from-cyan-400 via-sky-300 to-blue-500 bg-clip-text text-transparent">
              Agentic Vision-Language
            </span>
          </h1>

          <p className="text-sm sm:text-base text-slate-400 max-w-2xl mx-auto">
            Input single or multi-temporal satellite imagery with a natural query. Our central orchestrator router activates specialist vision-language tools and delivers grounded evidence with full execution traces.
          </p>
        </section>

        {/* Live Status Banner */}
        <section className="rounded-2xl p-4 sm:p-5 bg-gradient-to-r from-slate-900/90 via-slate-900/50 to-slate-900/90 border border-slate-800 shadow-xl">
          <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
            <div className="flex items-center space-x-3">
              <div className={`p-2.5 rounded-xl border ${health ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400' : 'bg-rose-500/10 border-rose-500/30 text-rose-400'}`}>
                {health ? <CheckCircle2 className="h-5 w-5" /> : <AlertCircle className="h-5 w-5" />}
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  {health ? 'API Service Connected & Ready' : 'Backend Connection Notice'}
                </h3>
                <p className="text-xs text-slate-400">
                  {health
                    ? `Environment: ${health.environment} • Server UTC: ${new Date(health.timestamp).toLocaleTimeString()}`
                    : healthError || 'Make sure FastAPI is running on http://localhost:8000'}
                </p>
              </div>
            </div>

            <div className="flex items-center space-x-2 text-xs text-slate-400">
              <span className="px-2.5 py-1 rounded bg-slate-800/80 border border-slate-700/50">FastAPI</span>
              <span className="px-2.5 py-1 rounded bg-slate-800/80 border border-slate-700/50">PyTorch</span>
              <span className="px-2.5 py-1 rounded bg-slate-800/80 border border-slate-700/50">Rasterio / OpenCV</span>
              <span className="px-2.5 py-1 rounded bg-slate-800/80 border border-slate-700/50">React + Vite</span>
            </div>
          </div>
        </section>

        {/* Specialist Tools Grid */}
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-white flex items-center space-x-2">
              <Cpu className="h-5 w-5 text-cyan-400" />
              <span>Specialist Capability Tools</span>
            </h2>
            <span className="text-xs text-slate-400">3 tools registered</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {presets.map((item) => {
              const Icon = item.icon;
              return (
                <div
                  key={item.id}
                  onClick={() => {
                    setSelectedPreset(item.id);
                    setQuery(item.query);
                  }}
                  className={`cursor-pointer rounded-2xl p-5 border transition-all duration-300 bg-gradient-to-b ${item.color} hover:scale-[1.02] relative group flex flex-col justify-between`}
                >
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-700/50">
                        <Icon className="h-5 w-5" />
                      </div>
                      <span className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${item.badge}`}>
                        {item.tag}
                      </span>
                    </div>

                    <h3 className="text-base font-bold text-white group-hover:text-cyan-300 transition-colors">
                      {item.title}
                    </h3>
                    <p className="text-xs text-slate-300/80 leading-relaxed">
                      {item.desc}
                    </p>
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between text-xs font-medium text-slate-400 group-hover:text-white">
                    <span>Use Sample Query</span>
                    <ArrowRight className="h-3.5 w-3.5 transform group-hover:translate-x-1 transition-transform" />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Interactive Query & Workflow Simulator */}
        <section className="rounded-2xl bg-[#0c1220] border border-slate-800 p-6 space-y-6 shadow-2xl">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-4">
            <div>
              <h2 className="text-base font-bold text-white flex items-center space-x-2">
                <Zap className="h-4 w-4 text-cyan-400" />
                <span>Agent Workflow Pipeline</span>
              </h2>
              <p className="text-xs text-slate-400">
                Type an Earth Observation question or select a preset to test the Orchestrator
              </p>
            </div>
            <div className="flex items-center space-x-2">
              <span className="text-xs px-2.5 py-1 rounded-md bg-cyan-950/50 border border-cyan-800/40 text-cyan-300">
                Router Target: {selectedPreset ? presets.find(p => p.id === selectedPreset)?.title : 'Auto-Detect'}
              </span>
            </div>
          </div>

          {/* Query input */}
          <div className="space-y-3">
            <label className="text-xs font-semibold text-slate-300 block">
              Natural Language Geospatial Query
            </label>
            <div className="flex flex-col sm:flex-row gap-3">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. Detect changes in vegetation canopy between T1 and T2 images..."
                className="flex-1 bg-slate-900/90 border border-slate-700/80 rounded-xl px-4 py-3 text-sm text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-cyan-500 focus:border-transparent transition-all"
              />
              <button
                disabled={!query.trim()}
                onClick={() => alert(`SatQuery AI Pipeline Ready! Query: "${query}"`)}
                className="px-6 py-3 rounded-xl font-semibold text-sm bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white shadow-lg shadow-cyan-500/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center space-x-2"
              >
                <span>Run Pipeline</span>
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Architecture Pipeline Steps */}
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2">
            {[
              { num: '01', title: 'Input Validator', desc: 'Checks CRS, formats & band counts' },
              { num: '02', title: 'Query Router', desc: 'Classifies task into VQA/CD/SAR' },
              { num: '03', title: 'Specialist Execution', desc: 'Runs domain ML inference adapter' },
              { num: '04', title: 'Evidence Trace', desc: 'Aggregates masks & audit trace' },
            ].map((step) => (
              <div key={step.num} className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-1">
                <div className="flex items-center space-x-2">
                  <span className="text-xs font-mono font-bold text-cyan-400">{step.num}</span>
                  <span className="text-xs font-bold text-white">{step.title}</span>
                </div>
                <p className="text-[11px] text-slate-400">{step.desc}</p>
              </div>
            ))}
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-[#090d16] py-6 text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>SatQuery AI • Remote-Sensing Vision-Language Assistant MVP</span>
          <span>FastAPI + PyTorch + Rasterio + React + Vite + Tailwind CSS</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
