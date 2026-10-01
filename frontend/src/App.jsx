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
  const [t1File, setT1File] = useState(null);
  const [t2File, setT2File] = useState(null);
  const [t1Preview, setT1Preview] = useState(null);
  const [t2Preview, setT2Preview] = useState(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  const isChangeDetection = selectedPreset === 'change';
  const isVqa = selectedPreset === 'vqa' || selectedPreset === null;

  useEffect(() => {
    if (!t1File) {
      setT1Preview(null);
      return undefined;
    }

    const previewUrl = URL.createObjectURL(t1File);
    setT1Preview(previewUrl);
    return () => URL.revokeObjectURL(previewUrl);
  }, [t1File]);

  useEffect(() => {
    if (!t2File) {
      setT2Preview(null);
      return undefined;
    }

    const previewUrl = URL.createObjectURL(t2File);
    setT2Preview(previewUrl);
    return () => URL.revokeObjectURL(previewUrl);
  }, [t2File]);

  const handleImageSelection = (setter) => (event) => {
    setter(event.target.files?.[0] || null);
    setAnalysisError(null);
    setAnalysisResult(null);
  };

  const handlePipelineRun = async () => {
    if (isChangeDetection) {
      if (!t1File || !t2File) {
        setAnalysisError('Select both the earlier T1 image and later T2 image before running analysis.');
        return;
      }
    } else {
      if (!t1File) {
        setAnalysisError('Please select a satellite image before asking a question.');
        return;
      }
    }

    setAnalysisLoading(true);
    setAnalysisError(null);
    setAnalysisResult(null);
    try {
      const filesToUpload = isChangeDetection ? [t1File, t2File] : [t1File];
      const result = await apiService.analyzeUpload(query, filesToUpload);
      setAnalysisResult(result);
    } catch (err) {
      setAnalysisError(
        err.response?.data?.detail || err.message || 'The analysis request failed.'
      );
    } finally {
      setAnalysisLoading(false);
    }
  };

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
                disabled={!query.trim() || analysisLoading || (isChangeDetection && (!t1File || !t2File))}
                onClick={handlePipelineRun}
                className="px-6 py-3 rounded-xl font-semibold text-sm bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white shadow-lg shadow-cyan-500/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center space-x-2"
              >
                {analysisLoading ? <Activity className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
                <span>{analysisLoading ? 'Processing...' : 'Run Pipeline'}</span>
              </button>
            </div>
          </div>

          {/* Image Upload Inputs */}
          {isChangeDetection ? (
            <div className="space-y-4 rounded-xl border border-emerald-500/20 bg-emerald-950/10 p-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Bi-Temporal Image Pair</h3>
                <p className="text-xs text-slate-400 mt-1">Upload the earlier image first, followed by the later image.</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {[
                  { label: 'T1 — Earlier Image', file: t1File, setter: setT1File },
                  { label: 'T2 — Later Image', file: t2File, setter: setT2File },
                ].map(({ label, file, setter }) => (
                  <label
                    key={label}
                    className={`cursor-pointer rounded-xl border p-4 transition-colors ${file
                      ? 'border-emerald-400/60 bg-emerald-500/10'
                      : 'border-slate-700/80 bg-slate-900/60 hover:border-emerald-400/50'}`}
                  >
                    <span className="text-xs font-semibold text-slate-200 block">{label}</span>
                    <span className="text-xs text-slate-400 block mt-2 truncate">
                      {file ? file.name : 'Choose PNG, JPG, JPEG, or TIFF'}
                    </span>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/tiff,.tif,.tiff"
                      onChange={handleImageSelection(setter)}
                      className="sr-only"
                    />
                  </label>
                ))}
              </div>

              {(t1Preview || t2Preview) && (
                <div className="grid grid-cols-2 gap-3">
                  {[{ label: 'T1', preview: t1Preview }, { label: 'T2', preview: t2Preview }].map(({ label, preview }) => (
                    <div key={label} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2">
                      <div className="text-[11px] font-semibold text-slate-400 mb-2">{label} preview</div>
                      {preview ? (
                        <img src={preview} alt={`${label} selected preview`} className="h-28 w-full object-contain rounded bg-slate-900" />
                      ) : (
                        <div className="h-28 flex items-center justify-center rounded bg-slate-900 text-xs text-slate-600">No image selected</div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4 rounded-xl border border-cyan-500/20 bg-cyan-950/10 p-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Satellite Image Upload (PaliGemma VQA)</h3>
                <p className="text-xs text-slate-400 mt-1">Upload an RGB satellite or remote sensing image for visual question answering.</p>
              </div>

              <label
                className={`cursor-pointer block rounded-xl border p-4 transition-colors ${t1File
                  ? 'border-cyan-400/60 bg-cyan-500/10'
                  : 'border-slate-700/80 bg-slate-900/60 hover:border-cyan-400/50'}`}
              >
                <span className="text-xs font-semibold text-slate-200 block">Satellite Image</span>
                <span className="text-xs text-slate-400 block mt-2 truncate">
                  {t1File ? t1File.name : 'Choose PNG, JPG, JPEG, or TIFF image'}
                </span>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/tiff,.tif,.tiff"
                  onChange={handleImageSelection(setT1File)}
                  className="sr-only"
                />
              </label>

              {t1Preview && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <div className="text-[11px] font-semibold text-slate-400 mb-2">Image Preview</div>
                  <img src={t1Preview} alt="Selected preview" className="h-44 w-full object-contain rounded bg-slate-900" />
                </div>
              )}
            </div>
          )}

          {/* Status Indicator during analysis */}
          {analysisLoading && (
            <div className="flex items-center space-x-3 rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-4 text-xs text-cyan-300">
              <Activity className="h-4 w-4 animate-spin text-cyan-400" />
              <span className="font-semibold">Analyzing image... (PaliGemma 2 VQA running)</span>
            </div>
          )}

          {analysisError && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{analysisError}</span>
            </div>
          )}

          {/* Analysis Results */}
          {analysisResult && (
            <div className="space-y-4 rounded-xl border border-cyan-500/20 bg-cyan-950/10 p-4">
              <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  <span>{isChangeDetection ? 'Change Detection Result' : 'PaliGemma 2 VQA Result'}</span>
                </h3>
                <span className="text-xs px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 font-medium">
                  {isChangeDetection ? 'Analysis Complete' : 'VQA complete'}
                </span>
              </div>

              {/* VQA Answer & Question display */}
              <div className="space-y-3 bg-slate-900/80 rounded-xl p-4 border border-slate-800">
                <div>
                  <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Question</div>
                  <div className="text-sm text-slate-200 mt-1 font-medium">{analysisResult.query}</div>
                </div>
                <div className="pt-2 border-t border-slate-800/80">
                  <div className="text-xs font-semibold text-cyan-400 uppercase tracking-wider">PaliGemma Answer</div>
                  <div className="text-base text-white mt-1 font-bold bg-slate-950/80 px-3 py-2 rounded-lg border border-cyan-500/30 inline-block">
                    {analysisResult.answer}
                  </div>
                </div>
              </div>

              {/* Visual Evidence Section */}
              {(() => {
                const meta = analysisResult.metadata || {};
                const struct = analysisResult.structured_output || {};
                const boxes = analysisResult.boxes || meta.boxes || struct.boxes || [];
                return (
                  <div className="space-y-3 bg-slate-900/80 rounded-xl p-4 border border-slate-800">
                    <div className="flex items-center justify-between">
                      <div className="text-xs font-semibold text-cyan-400 uppercase tracking-wider flex items-center space-x-2">
                        <Layers className="h-4 w-4 text-cyan-400" />
                        <span>Visual Evidence</span>
                      </div>
                      <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                        {boxes.length > 0 ? `${boxes.length} bounding box(es)` : 'Unavailable'}
                      </span>
                    </div>

                    {boxes.length > 0 ? (
                      <div className="space-y-3">
                        <div className="relative rounded-lg overflow-hidden border border-cyan-500/40 bg-slate-950 inline-block max-w-full">
                          {t1Preview && (
                            <img src={t1Preview} alt="Grounded Satellite Image" className="max-h-72 object-contain block mx-auto" />
                          )}
                          {/* Overlay bounding boxes */}
                          {boxes.map((box, idx) => {
                            const imgW = box.image_width || 1;
                            const imgH = box.image_height || 1;
                            const nx1 = box.x1 > 1.0 ? box.x1 / imgW : box.x1;
                            const ny1 = box.y1 > 1.0 ? box.y1 / imgH : box.y1;
                            const nx2 = box.x2 > 1.0 ? box.x2 / imgW : box.x2;
                            const ny2 = box.y2 > 1.0 ? box.y2 / imgH : box.y2;
                            return (
                              <div
                                key={idx}
                                className="absolute border-2 border-cyan-400 bg-cyan-500/25 rounded pointer-events-none shadow-lg shadow-cyan-500/20"
                                style={{
                                  top: `${Math.max(0, ny1 * 100)}%`,
                                  left: `${Math.max(0, nx1 * 100)}%`,
                                  width: `${Math.min(100, Math.max(2, (nx2 - nx1) * 100))}%`,
                                  height: `${Math.min(100, Math.max(2, (ny2 - ny1) * 100))}%`,
                                }}
                              >
                                <span className="absolute -top-5 left-0 bg-cyan-950/90 text-cyan-300 border border-cyan-500/60 text-[10px] font-bold px-1.5 py-0.5 rounded shadow whitespace-nowrap">
                                  {box.label.toUpperCase()} {box.confidence ? `(${(box.confidence * 100).toFixed(0)}%)` : ''}
                                </span>
                              </div>
                            );
                          })}
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs font-mono">
                          {boxes.map((box, idx) => (
                            <div key={idx} className="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 flex items-center justify-between text-slate-300">
                              <span className="text-cyan-300 font-bold uppercase">{box.label}</span>
                              <span className="text-slate-400 text-[11px]">
                                {box.confidence ? `Conf: ${(box.confidence * 100).toFixed(0)}% ` : ''}
                                [{box.x1.toFixed(1)}, {box.y1.toFixed(1)}, {box.x2.toFixed(1)}, {box.y2.toFixed(1)}]
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs text-slate-400 bg-slate-950/50 p-3 rounded-lg border border-slate-800/60 flex items-center space-x-2">
                        <AlertCircle className="h-4 w-4 text-slate-500 shrink-0" />
                        <span>Scene-level / non-spatial query (no localized bounding boxes needed). To trigger visual grounding, ask spatial/object queries like <em>"Are there buildings?"</em> or <em>"Locate water bodies"</em>.</span>
                      </div>
                    )}
                  </div>
                );
              })()}

              {/* Metrics / Debug Metadata Section */}
              <details className="text-xs text-slate-400 bg-slate-900/60 rounded-xl p-3 border border-slate-800/80" open>
                <summary className="font-semibold text-slate-300 cursor-pointer select-none">
                  Inference Metadata & Execution Details
                </summary>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mt-3 pt-3 border-t border-slate-800">
                  {(() => {
                    const meta = analysisResult.metadata || {};
                    const struct = analysisResult.structured_output || {};
                    const mergedMeta = { ...meta, ...(struct.model_metadata || {}) };
                    return [
                      ['model', mergedMeta.model || 'google/paligemma2-3b-pt-224'],
                      ['device', mergedMeta.device || 'cuda'],
                      ['quantization', mergedMeta.quantization || '4-bit NF4'],
                      ['vqa_time_ms', meta.vqa_inference_time_ms != null ? `${meta.vqa_inference_time_ms} ms` : (struct.vqa_inference_time_ms != null ? `${struct.vqa_inference_time_ms} ms` : 'N/A')],
                      ['grounding_time_ms', meta.grounding_inference_time_ms != null ? `${meta.grounding_inference_time_ms} ms` : (struct.grounding_inference_time_ms != null ? `${struct.grounding_inference_time_ms} ms` : 'N/A')],
                      ['total_time_ms', meta.total_inference_time_ms != null ? `${meta.total_inference_time_ms} ms` : (struct.total_inference_time_ms != null ? `${struct.total_inference_time_ms} ms` : 'N/A')],
                    ].map(([label, value]) => (
                      <div key={label} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                        <div className="text-[10px] uppercase font-mono text-slate-500">{label}</div>
                        <div className="text-xs font-mono font-semibold text-slate-200 mt-1 truncate">{value}</div>
                      </div>
                    ));
                  })()}
                </div>
              </details>
            </div>
          )}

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
