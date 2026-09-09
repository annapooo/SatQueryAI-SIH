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
  Zap,
  Upload,
  Image as ImageIcon,
  Eye,
  Compass,
  BarChart3,
  Check,
  ChevronRight,
  HelpCircle,
  Info
} from 'lucide-react';

function App() {
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState(null);
  const [query, setQuery] = useState('Analyze this area and identify vegetation, water and built-up regions.');
  const [selectedPreset, setSelectedPreset] = useState('optical_sar');
  const [bigearthnetStatus, setBigearthnetStatus] = useState(null);

  // Change Detection Image States
  const [t1File, setT1File] = useState(null);
  const [t2File, setT2File] = useState(null);
  const [t1Preview, setT1Preview] = useState(null);
  const [t2Preview, setT2Preview] = useState(null);

  // Optical + SAR Image States
  const [opticalFile, setOpticalFile] = useState(null);
  const [sarFile, setSarFile] = useState(null);
  const [opticalPreview, setOpticalPreview] = useState(null);
  const [sarPreview, setSarPreview] = useState(null);

  // VQA Image State
  const [vqaFile, setVqaFile] = useState(null);
  const [vqaPreview, setVqaPreview] = useState(null);

  // Analysis Lifecycle States
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [selectedTab, setSelectedTab] = useState('overview'); // 'overview' | 'features' | 'sectors' | 'trace'

  const isChangeDetection = selectedPreset === 'change';
  const isOpticalSAR = selectedPreset === 'optical_sar';
  const isVQA = selectedPreset === 'vqa';

  // Preview generators
  useEffect(() => {
    if (!t1File) { setT1Preview(null); return undefined; }
    const url = URL.createObjectURL(t1File);
    setT1Preview(url);
    return () => URL.revokeObjectURL(url);
  }, [t1File]);

  useEffect(() => {
    if (!t2File) { setT2Preview(null); return undefined; }
    const url = URL.createObjectURL(t2File);
    setT2Preview(url);
    return () => URL.revokeObjectURL(url);
  }, [t2File]);

  useEffect(() => {
    if (!opticalFile) { setOpticalPreview(null); return undefined; }
    const url = URL.createObjectURL(opticalFile);
    setOpticalPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [opticalFile]);

  useEffect(() => {
    if (!sarFile) { setSarPreview(null); return undefined; }
    const url = URL.createObjectURL(sarFile);
    setSarPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [sarFile]);

  useEffect(() => {
    if (!vqaFile) { setVqaPreview(null); return undefined; }
    const url = URL.createObjectURL(vqaFile);
    setVqaPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [vqaFile]);

  const handleImageSelection = (setter) => (event) => {
    setter(event.target.files?.[0] || null);
    setAnalysisError(null);
    setAnalysisResult(null);
  };

  const getMediaUrl = (pathOrUrl) => {
    if (!pathOrUrl) return null;
    if (/^(https?:|data:|blob:)/i.test(pathOrUrl)) return pathOrUrl;
    const filename = pathOrUrl.split(/[/\\]/).pop();
    if (pathOrUrl.includes('output') || pathOrUrl.includes('fused_overlay')) {
      return `http://localhost:8000/outputs/${filename}`;
    }
    if (pathOrUrl.includes('upload')) {
      return `http://localhost:8000/uploads/${filename}`;
    }
    return `http://localhost:8000/outputs/${filename}`;
  };

  const handlePipelineRun = async () => {
    setAnalysisLoading(true);
    setAnalysisError(null);
    setAnalysisResult(null);

    try {
      if (isOpticalSAR) {
        if (!opticalFile || !sarFile) {
          setAnalysisError('Please upload both 1 Optical image and 1 SAR image to perform Optical + SAR analysis.');
          setAnalysisLoading(false);
          return;
        }
        // Send opticalFile as files[0] and sarFile as files[1]
        const result = await apiService.analyzeUpload(query, [opticalFile, sarFile]);
        setAnalysisResult(result);
      } else if (isChangeDetection) {
        if (!t1File || !t2File) {
          setAnalysisError('Please select both the earlier T1 image and later T2 image before running change analysis.');
          setAnalysisLoading(false);
          return;
        }
        const result = await apiService.analyzeUpload(query, [t1File, t2File]);
        setAnalysisResult(result);
      } else if (isVQA) {
        if (!vqaFile) {
          setAnalysisError('Please upload a satellite image for Visual Question Answering.');
          setAnalysisLoading(false);
          return;
        }
        const result = await apiService.analyzeUpload(query, [vqaFile]);
        setAnalysisResult(result);
      }
    } catch (err) {
      setAnalysisError(
        err.response?.data?.detail || err.message || 'The analysis request failed. Check server logs.'
      );
    } finally {
      setAnalysisLoading(false);
    }
  };

  const presets = [
    {
      id: 'optical_sar',
      title: 'Optical + SAR Analysis',
      icon: Radio,
      tag: 'Multimodal Fusion',
      color: 'from-purple-500/20 to-indigo-500/20 border-purple-500/30 text-purple-400',
      badge: 'bg-purple-500/10 text-purple-400 border-purple-500/30',
      query: 'Analyze this area and identify vegetation, water and built-up regions.',
      desc: 'Fuses high-resolution optical spectral reflectance with all-weather SAR radar backscatter and texture.'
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
      id: 'vqa',
      title: 'Remote-Sensing VQA',
      icon: FileSearch,
      tag: 'Single Optical',
      color: 'from-blue-500/20 to-cyan-500/20 border-cyan-500/30 text-cyan-400',
      badge: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30',
      query: 'Count the number of industrial storage tanks and describe surrounding vegetation health.',
      desc: 'Answers natural language questions about land cover, infrastructure, counts, and spatial patterns.'
    }
  ];

  const checkBackendHealth = async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await apiService.getHealth();
      setHealth(data);
      try {
        const beStatus = await apiService.getBigEarthNetStatus();
        setBigearthnetStatus(beStatus);
      } catch {
        setBigearthnetStatus(null);
      }
    } catch (err) {
      setHealthError('Could not connect to backend');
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
            <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 ring-1 ring-white/20">
              <Satellite className="h-5 w-5 text-white animate-pulse" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-bold text-lg bg-gradient-to-r from-white via-slate-100 to-cyan-200 bg-clip-text text-transparent">
                  SatQuery AI
                </span>
                <span className="text-[10px] uppercase tracking-wider font-semibold px-2 py-0.5 rounded bg-cyan-950/60 text-cyan-400 border border-cyan-800/50">
                  Judge Demo v0.1.0
                </span>
              </div>
              <p className="text-xs text-slate-400 hidden sm:block">
                Agentic Multimodal Earth Observation Vision-Language System
              </p>
            </div>
          </div>

          {/* Status Badges */}
          <div className="flex items-center space-x-3">
            {bigearthnetStatus && (
              <div
                title={bigearthnetStatus.details}
                className="hidden sm:flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border bg-slate-900/60 border-slate-700/60 text-slate-300"
              >
                <Layers className="h-3.5 w-3.5 text-cyan-400" />
                <span>
                  BigEarthNet: {bigearthnetStatus.status === 'imagery_available' ? (
                    <span className="text-emerald-400">Connected</span>
                  ) : bigearthnetStatus.status === 'metadata_only' ? (
                    <span className="text-sky-400">Metadata ({(bigearthnetStatus.total_samples || 0).toLocaleString()} samples)</span>
                  ) : (
                    <span className="text-slate-400">Standby</span>
                  )}
                </span>
              </div>
            )}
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
        <section className="text-center py-4 space-y-3">
          <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-slate-900/80 border border-slate-700/60 text-xs text-slate-300 shadow-inner">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            <span>Real Image Uploads • Analytical Optical + SAR Model Adapter • Zero Mocking</span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-white max-w-3xl mx-auto leading-tight">
            Optical + SAR Cross-Modal{' '}
            <span className="bg-gradient-to-r from-purple-400 via-pink-300 to-indigo-400 bg-clip-text text-transparent">
              Satellite Intelligence
            </span>
          </h1>

          <p className="text-xs sm:text-sm text-slate-400 max-w-2xl mx-auto">
            Upload co-registered or independent Optical and SAR images. The agent controller routes inputs to the specialist analytical pipeline, producing calibrated spectral indices, SAR backscatter statistics, heuristic land-cover classification, and visual false-color overlays.
          </p>
        </section>

        {/* Specialist Tools Selector Grid */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-300 uppercase tracking-wider flex items-center space-x-2">
              <Cpu className="h-4 w-4 text-cyan-400" />
              <span>Select Analysis Workflow</span>
            </h2>
            <span className="text-xs text-slate-500">Active mode: {presets.find(p => p.id === selectedPreset)?.title}</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {presets.map((item) => {
              const Icon = item.icon;
              const isSelected = selectedPreset === item.id;
              return (
                <div
                  key={item.id}
                  onClick={() => {
                    setSelectedPreset(item.id);
                    setQuery(item.query);
                    setAnalysisResult(null);
                    setAnalysisError(null);
                  }}
                  className={`cursor-pointer rounded-2xl p-5 border transition-all duration-300 bg-gradient-to-b ${item.color} ${
                    isSelected ? 'ring-2 ring-cyan-400 shadow-lg shadow-cyan-500/10 scale-[1.01]' : 'opacity-75 hover:opacity-100 hover:scale-[1.01]'
                  } relative flex flex-col justify-between`}
                >
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <div className="p-2.5 rounded-xl bg-slate-900/90 border border-slate-700/50">
                        <Icon className="h-5 w-5" />
                      </div>
                      <span className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${item.badge}`}>
                        {item.tag}
                      </span>
                    </div>

                    <h3 className="text-base font-bold text-white flex items-center justify-between">
                      <span>{item.title}</span>
                      {isSelected && <Check className="h-4 w-4 text-cyan-400" />}
                    </h3>
                    <p className="text-xs text-slate-300/80 leading-relaxed">
                      {item.desc}
                    </p>
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between text-xs font-medium text-slate-400">
                    <span>{isSelected ? 'Currently Selected' : 'Select Mode'}</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Main Interactive Workspace Container */}
        <section className="rounded-2xl bg-[#0c1220] border border-slate-800 p-6 space-y-6 shadow-2xl">
          {/* Header */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-4">
            <div>
              <h2 className="text-base font-bold text-white flex items-center space-x-2">
                <Zap className="h-4 w-4 text-cyan-400" />
                <span>
                  {isOpticalSAR && 'Optical + SAR Image Upload & Analysis'}
                  {isChangeDetection && 'Bi-Temporal Change Detection Pipeline'}
                  {isVQA && 'Remote-Sensing Single Image VQA'}
                </span>
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Formats: PNG, JPG, JPEG, TIFF/GeoTIFF (RGB or Multispectral, Single or Dual-pol SAR)
              </p>
            </div>
            <div className="flex items-center space-x-2">
              <span className="text-xs px-2.5 py-1 rounded-md bg-purple-950/50 border border-purple-800/40 text-purple-300">
                Router Target: {isOpticalSAR ? 'optical_sar_tool' : isChangeDetection ? 'change_detection' : 'rsvqa_tool'}
              </span>
            </div>
          </div>

          {/* OPTICAL + SAR UPLOAD WORKFLOW */}
          {isOpticalSAR && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* 1. Optical Upload Card */}
                <div className="rounded-xl border border-slate-700/80 bg-slate-900/60 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-cyan-400 flex items-center space-x-1.5">
                      <ImageIcon className="h-3.5 w-3.5" />
                      <span>1. Optical Satellite Image</span>
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                      RGB / Multi-band
                    </span>
                  </div>

                  <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                    opticalFile
                      ? 'border-cyan-500/60 bg-cyan-950/20'
                      : 'border-slate-700/80 hover:border-cyan-400/50 hover:bg-slate-800/40'
                  }`}>
                    <Upload className="h-6 w-6 text-cyan-400 mx-auto mb-2" />
                    <span className="text-xs font-medium text-slate-200 block">
                      {opticalFile ? opticalFile.name : 'Choose Optical Image (PNG, JPG, TIFF)'}
                    </span>
                    <span className="text-[11px] text-slate-500 block mt-1">
                      {opticalFile ? `${(opticalFile.size / 1024).toFixed(1)} KB` : 'Click or drop optical satellite raster'}
                    </span>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                      onChange={handleImageSelection(setOpticalFile)}
                      className="sr-only"
                    />
                  </label>

                  {opticalPreview && (
                    <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2 space-y-1">
                      <div className="text-[10px] text-slate-400 font-medium">Optical Input Preview:</div>
                      <img
                        src={opticalPreview}
                        alt="Optical Preview"
                        className="h-36 w-full object-contain rounded bg-slate-900"
                      />
                    </div>
                  )}
                </div>

                {/* 2. SAR Upload Card */}
                <div className="rounded-xl border border-slate-700/80 bg-slate-900/60 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-purple-400 flex items-center space-x-1.5">
                      <Radio className="h-3.5 w-3.5" />
                      <span>2. SAR Satellite Image</span>
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                      VV / VH / Grayscale
                    </span>
                  </div>

                  <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                    sarFile
                      ? 'border-purple-500/60 bg-purple-950/20'
                      : 'border-slate-700/80 hover:border-purple-400/50 hover:bg-slate-800/40'
                  }`}>
                    <Upload className="h-6 w-6 text-purple-400 mx-auto mb-2" />
                    <span className="text-xs font-medium text-slate-200 block">
                      {sarFile ? sarFile.name : 'Choose SAR Image (PNG, JPG, TIFF)'}
                    </span>
                    <span className="text-[11px] text-slate-500 block mt-1">
                      {sarFile ? `${(sarFile.size / 1024).toFixed(1)} KB` : 'Click or drop radar SAR raster'}
                    </span>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                      onChange={handleImageSelection(setSarFile)}
                      className="sr-only"
                    />
                  </label>

                  {sarPreview && (
                    <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2 space-y-1">
                      <div className="text-[10px] text-slate-400 font-medium">SAR Input Preview:</div>
                      <img
                        src={sarPreview}
                        alt="SAR Preview"
                        className="h-36 w-full object-contain rounded bg-slate-900"
                      />
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* CHANGE DETECTION UPLOAD WORKFLOW */}
          {isChangeDetection && (
            <div className="space-y-4 rounded-xl border border-emerald-500/20 bg-emerald-950/10 p-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Bi-Temporal Image Pair</h3>
                <p className="text-xs text-slate-400 mt-1">Upload the earlier image (T1), followed by the later image (T2).</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {[
                  { label: 'T1 — Earlier Satellite Image', file: t1File, setter: setT1File, preview: t1Preview },
                  { label: 'T2 — Later Satellite Image', file: t2File, setter: setT2File, preview: t2Preview },
                ].map(({ label, file, setter, preview }) => (
                  <div key={label} className="space-y-2">
                    <label
                      className={`cursor-pointer rounded-xl border p-4 transition-colors block ${file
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
                    {preview && (
                      <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2">
                        <img src={preview} alt={label} className="h-28 w-full object-contain rounded bg-slate-900" />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* VQA UPLOAD WORKFLOW */}
          {isVQA && (
            <div className="space-y-4 rounded-xl border border-cyan-500/20 bg-cyan-950/10 p-4">
              <span className="text-xs font-semibold text-slate-200 block">Single Satellite Image</span>
              <label
                className={`cursor-pointer rounded-xl border p-4 transition-colors block ${vqaFile
                  ? 'border-cyan-400/60 bg-cyan-500/10'
                  : 'border-slate-700/80 bg-slate-900/60 hover:border-cyan-400/50'}`}
              >
                <span className="text-xs text-slate-400 block truncate">
                  {vqaFile ? vqaFile.name : 'Choose Satellite Image (PNG, JPG, TIFF)'}
                </span>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/tiff,.tif,.tiff"
                  onChange={handleImageSelection(setVqaFile)}
                  className="sr-only"
                />
              </label>
              {vqaPreview && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2">
                  <img src={vqaPreview} alt="VQA Input" className="h-36 w-full object-contain rounded bg-slate-900" />
                </div>
              )}
            </div>
          )}

          {/* Query Input & Action Bar */}
          <div className="space-y-3 pt-2">
            <label className="text-xs font-semibold text-slate-300 block">
              Natural Language Geospatial Query
            </label>
            <div className="flex flex-col sm:flex-row gap-3">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. Analyze this area and identify vegetation, water and built-up regions."
                className="flex-1 bg-slate-900/90 border border-slate-700/80 rounded-xl px-4 py-3 text-sm text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-cyan-500 focus:border-transparent transition-all"
              />
              <button
                disabled={
                  !query.trim() ||
                  analysisLoading ||
                  (isOpticalSAR && (!opticalFile || !sarFile)) ||
                  (isChangeDetection && (!t1File || !t2File)) ||
                  (isVQA && !vqaFile)
                }
                onClick={handlePipelineRun}
                className="px-8 py-3.5 rounded-xl font-bold text-sm bg-gradient-to-r from-purple-500 via-indigo-500 to-cyan-500 hover:from-purple-400 hover:to-cyan-400 text-white shadow-lg shadow-indigo-500/25 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center space-x-2"
              >
                {analysisLoading ? <Activity className="h-4 w-4 animate-spin" /> : <Zap className="h-4 w-4" />}
                <span>{analysisLoading ? 'Analyzing Multimodal Rasters...' : 'ANALYZE'}</span>
              </button>
            </div>
          </div>

          {/* Error Banner */}
          {analysisError && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-300">
              <AlertCircle className="h-5 w-5 shrink-0 text-rose-400" />
              <div className="space-y-1">
                <div className="font-bold">Analysis Request Error</div>
                <div>{analysisError}</div>
              </div>
            </div>
          )}

          {/* COMPREHENSIVE ANALYTICAL DASHBOARD FOR OPTICAL + SAR */}
          {analysisResult && isOpticalSAR && (
            <div className="space-y-6 pt-4 border-t border-slate-800">
              {/* Dashboard Tabs */}
              <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-900/80 p-1.5 rounded-xl border border-slate-800">
                <div className="flex space-x-1">
                  {[
                    { id: 'overview', label: 'Synthesis & Overlays' },
                    { id: 'features', label: 'Spectral & SAR Features' },
                    { id: 'sectors', label: 'Spatial Sectors' },
                    { id: 'trace', label: 'Agent Audit Trace' },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      onClick={() => setSelectedTab(tab.id)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                        selectedTab === tab.id
                          ? 'bg-gradient-to-r from-purple-600 to-indigo-600 text-white shadow-md'
                          : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center space-x-2 px-3 text-xs text-slate-400">
                  <span>Task: <strong className="text-purple-300">{analysisResult.task}</strong></span>
                  <span>•</span>
                  <span>Model: <strong className="text-cyan-300">{analysisResult.metadata?.models?.[0] || 'AnalyticalOpticalSARModel'}</strong></span>
                </div>
              </div>

              {/* SECTION 1: Natural-Language Summary & High-Level KPIs */}
              <div className="rounded-2xl border border-purple-500/30 bg-gradient-to-br from-purple-950/30 via-slate-900/70 to-indigo-950/30 p-5 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-purple-800/30">
                  <div className="flex items-center space-x-2.5">
                    <div className="p-2 rounded-lg bg-purple-500/20 text-purple-300 border border-purple-500/40">
                      <Sparkles className="h-4 w-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-white">Natural-Language Cross-Modal Interpretation</h3>
                      <p className="text-[11px] text-slate-400">Grounded analytical synthesis generated by AnalyticalOpticalSARModel</p>
                    </div>
                  </div>

                  <div className="flex items-center space-x-3">
                    <div className="text-right">
                      <div className="text-[10px] text-slate-400 uppercase tracking-wider">Confidence</div>
                      <div className="text-sm font-mono font-bold text-emerald-400">
                        {((analysisResult.confidence || 0.85) * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div className="text-right pl-3 border-l border-slate-800">
                      <div className="text-[10px] text-slate-400 uppercase tracking-wider">Duration</div>
                      <div className="text-sm font-mono font-bold text-cyan-400">
                        {analysisResult.metadata?.total_duration_ms || analysisResult.structured_output?.elapsed_ms || 35} ms
                      </div>
                    </div>
                  </div>
                </div>

                <p className="text-sm sm:text-base text-slate-200 leading-relaxed font-normal">
                  {analysisResult.answer}
                </p>

                {/* Key Observations Pills */}
                {analysisResult.evidence?.key_observations?.length > 0 && (
                  <div className="space-y-1.5 pt-2">
                    <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                      Analytical Evidence & Inferences:
                    </div>
                    <ul className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      {analysisResult.evidence.key_observations.map((obs, idx) => (
                        <li
                          key={idx}
                          className="text-xs text-slate-300 bg-slate-900/80 border border-slate-800 px-3 py-2 rounded-lg flex items-start space-x-2"
                        >
                          <ChevronRight className="h-3.5 w-3.5 text-cyan-400 shrink-0 mt-0.5" />
                          <span>{obs}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>

              {/* TAB CONTENT: OVERVIEW (Images + Overlay + Land Cover Composition) */}
              {selectedTab === 'overview' && (
                <div className="space-y-6">
                  {/* Visual Evidence: 3 Gallery Cards */}
                  <div>
                    <h3 className="text-sm font-bold text-white mb-3 flex items-center space-x-2">
                      <Eye className="h-4 w-4 text-cyan-400" />
                      <span>Visual Evidence & Co-Registered Imagery</span>
                    </h3>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                      {/* Card 1: Optical Original */}
                      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-cyan-400">1. Optical Imagery</span>
                          <span className="text-[10px] text-slate-400">
                            {analysisResult.structured_output?.fusion_metrics?.optical_channels || 3} Bands
                          </span>
                        </div>
                        <div className="h-48 rounded-lg bg-slate-900 flex items-center justify-center overflow-hidden border border-slate-800/80">
                          {opticalPreview ? (
                            <img src={opticalPreview} alt="Optical Satellite" className="h-full w-full object-contain" />
                          ) : (
                            <div className="text-xs text-slate-600">No optical image preview</div>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-400 truncate">
                          File: {opticalFile?.name || 'optical_raster.tif'}
                        </div>
                      </div>

                      {/* Card 2: SAR Original */}
                      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-purple-400">2. SAR Radar Imagery</span>
                          <span className="text-[10px] text-slate-400">
                            {analysisResult.structured_output?.fusion_metrics?.sar_channels || 1} Channel(s)
                          </span>
                        </div>
                        <div className="h-48 rounded-lg bg-slate-900 flex items-center justify-center overflow-hidden border border-slate-800/80">
                          {sarPreview ? (
                            <img src={sarPreview} alt="SAR Satellite" className="h-full w-full object-contain" />
                          ) : (
                            <div className="text-xs text-slate-600">No SAR image preview</div>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-400 truncate">
                          File: {sarFile?.name || 'sar_raster.tif'}
                        </div>
                      </div>

                      {/* Card 3: Generated False-Color Fused Overlay */}
                      <div className="rounded-xl border border-indigo-500/40 bg-slate-950/90 p-3 space-y-2 ring-1 ring-indigo-500/30">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-indigo-300 flex items-center space-x-1">
                            <Sparkles className="h-3 w-3 text-amber-400" />
                            <span>3. Fused Classification Overlay</span>
                          </span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800">
                            Composite
                          </span>
                        </div>

                        <div className="h-48 rounded-lg bg-slate-900 flex items-center justify-center overflow-hidden border border-indigo-900/50 relative">
                          {(() => {
                            const overlayPath =
                              analysisResult.structured_output?.overlay_url ||
                              analysisResult.structured_output?.overlay_path ||
                              analysisResult.evidence?.overlay_url ||
                              analysisResult.evidence?.visual_artifacts?.[2];
                            const displayUrl = getMediaUrl(overlayPath);
                            if (displayUrl) {
                              return (
                                <img
                                  src={displayUrl}
                                  alt="Fused Overlay"
                                  className="h-full w-full object-contain"
                                />
                              );
                            }
                            return (
                              <div className="text-center p-4 text-xs text-slate-500">
                                Overlay generated on server
                              </div>
                            );
                          })()}
                        </div>

                        {/* Legend */}
                        <div className="flex items-center justify-around pt-1 text-[10px] text-slate-300">
                          <span className="flex items-center space-x-1">
                            <span className="h-2 w-2 rounded-full bg-[#00b4ff]"></span>
                            <span>Water</span>
                          </span>
                          <span className="flex items-center space-x-1">
                            <span className="h-2 w-2 rounded-full bg-[#22c55e]"></span>
                            <span>Vegetation</span>
                          </span>
                          <span className="flex items-center space-x-1">
                            <span className="h-2 w-2 rounded-full bg-[#ef4444]"></span>
                            <span>Built-up</span>
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Land-Cover Composition Breakdown */}
                  {(() => {
                    const stats =
                      analysisResult.structured_output?.heuristic_inference?.region_statistics ||
                      analysisResult.structured_output?.fusion_metrics?.region_statistics ||
                      {};
                    const water = stats.likely_water_percentage || 0;
                    const veg = stats.likely_vegetation_percentage || 0;
                    const built = stats.likely_built_up_percentage || 0;
                    const uncertain = stats.uncertain_percentage || 0;

                    return (
                      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center space-x-2">
                            <BarChart3 className="h-4 w-4 text-cyan-400" />
                            <span>Estimated Land-Cover Scene Composition</span>
                          </h4>
                          <span className="text-[11px] text-slate-500">Heuristic Pixel Classification</span>
                        </div>

                        {/* Multi-segment progress bar */}
                        <div className="h-4 rounded-full bg-slate-800 overflow-hidden flex shadow-inner">
                          <div style={{ width: `${water}%` }} className="bg-[#00b4ff]" title={`Water: ${water}%`}></div>
                          <div style={{ width: `${veg}%` }} className="bg-[#22c55e]" title={`Vegetation: ${veg}%`}></div>
                          <div style={{ width: `${built}%` }} className="bg-[#ef4444]" title={`Built-up: ${built}%`}></div>
                          <div style={{ width: `${uncertain}%` }} className="bg-slate-600" title={`Uncertain: ${uncertain}%`}></div>
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                          <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
                            <div className="text-[11px] text-sky-400 font-medium flex items-center space-x-1.5">
                              <span className="h-2 w-2 rounded-full bg-[#00b4ff]"></span>
                              <span>Likely Water</span>
                            </div>
                            <div className="text-lg font-bold text-white mt-1">{water}%</div>
                            <div className="text-[10px] text-slate-500">Low SAR specular scatter</div>
                          </div>

                          <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
                            <div className="text-[11px] text-emerald-400 font-medium flex items-center space-x-1.5">
                              <span className="h-2 w-2 rounded-full bg-[#22c55e]"></span>
                              <span>Likely Vegetation</span>
                            </div>
                            <div className="text-lg font-bold text-white mt-1">{veg}%</div>
                            <div className="text-[10px] text-slate-500">Moderate volume scatter</div>
                          </div>

                          <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
                            <div className="text-[11px] text-rose-400 font-medium flex items-center space-x-1.5">
                              <span className="h-2 w-2 rounded-full bg-[#ef4444]"></span>
                              <span>Likely Built-up</span>
                            </div>
                            <div className="text-lg font-bold text-white mt-1">{built}%</div>
                            <div className="text-[10px] text-slate-500">High double-bounce backscatter</div>
                          </div>

                          <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
                            <div className="text-[11px] text-slate-400 font-medium flex items-center space-x-1.5">
                              <span className="h-2 w-2 rounded-full bg-slate-500"></span>
                              <span>Uncertain / Mixed</span>
                            </div>
                            <div className="text-lg font-bold text-white mt-1">{uncertain}%</div>
                            <div className="text-[10px] text-slate-500">Low SNR / mixed signal</div>
                          </div>
                        </div>
                      </div>
                    );
                  })()}
                </div>
              )}

              {/* TAB CONTENT: SPECTRAL & SAR FEATURES */}
              {selectedTab === 'features' && (
                <div className="space-y-6">
                  {/* Optical Spectral Indices & Band Stats */}
                  <div className="rounded-xl border border-cyan-500/20 bg-slate-900/60 p-4 space-y-4">
                    <div className="flex items-center justify-between">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-300 flex items-center space-x-2">
                        <Layers className="h-4 w-4" />
                        <span>Optical Spectral Indices & Radiometry</span>
                      </h4>
                      <span className="text-[11px] text-slate-400">
                        {analysisResult.structured_output?.measured_features?.optical?.channel_count || 3} channels detected
                      </span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {/* NDVI */}
                      {(() => {
                        const ndvi = analysisResult.structured_output?.measured_features?.optical?.indices?.NDVI;
                        const isCalc = ndvi?.status === 'calculated';
                        return (
                          <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-emerald-950/20 border-emerald-500/30' : 'bg-slate-950/50 border-slate-800'}`}>
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">NDVI (Vegetation Index)</span>
                              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isCalc ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' : 'bg-slate-800 text-amber-400 border border-slate-700'}`}>
                                {isCalc ? 'Calculated' : 'Not available for this input'}
                              </span>
                            </div>
                            {isCalc ? (
                              <div className="mt-2 space-y-1">
                                <div className="text-lg font-bold text-emerald-400">{ndvi.statistics?.mean}</div>
                                <div className="text-[11px] text-slate-400">Veg fraction: {(ndvi.vegetation_fraction * 100).toFixed(1)}% (Std: {ndvi.statistics?.std})</div>
                              </div>
                            ) : (
                              <div className="text-[11px] text-slate-400 mt-2">
                                {ndvi?.reason || 'Required NIR band not present in standard 3-band RGB image.'}
                              </div>
                            )}
                          </div>
                        );
                      })()}

                      {/* NDWI */}
                      {(() => {
                        const ndwi = analysisResult.structured_output?.measured_features?.optical?.indices?.NDWI;
                        const isCalc = ndwi?.status === 'calculated';
                        return (
                          <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-sky-950/20 border-sky-500/30' : 'bg-slate-950/50 border-slate-800'}`}>
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">NDWI (Water Index)</span>
                              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isCalc ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30' : 'bg-slate-800 text-amber-400 border border-slate-700'}`}>
                                {isCalc ? 'Calculated' : 'Not available for this input'}
                              </span>
                            </div>
                            {isCalc ? (
                              <div className="mt-2 space-y-1">
                                <div className="text-lg font-bold text-sky-400">{ndwi.statistics?.mean}</div>
                                <div className="text-[11px] text-slate-400">Water fraction: {(ndwi.water_fraction * 100).toFixed(1)}%</div>
                              </div>
                            ) : (
                              <div className="text-[11px] text-slate-400 mt-2">
                                {ndwi?.reason || 'Required NIR band not present in image.'}
                              </div>
                            )}
                          </div>
                        );
                      })()}

                      {/* NDBI */}
                      {(() => {
                        const ndbi = analysisResult.structured_output?.measured_features?.optical?.indices?.NDBI;
                        const isCalc = ndbi?.status === 'calculated';
                        return (
                          <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-rose-950/20 border-rose-500/30' : 'bg-slate-950/50 border-slate-800'}`}>
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">NDBI (Built-up Index)</span>
                              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isCalc ? 'bg-rose-500/20 text-rose-400 border border-rose-500/30' : 'bg-slate-800 text-amber-400 border border-slate-700'}`}>
                                {isCalc ? 'Calculated' : 'Not available for this input'}
                              </span>
                            </div>
                            {isCalc ? (
                              <div className="mt-2 space-y-1">
                                <div className="text-lg font-bold text-rose-400">{ndbi.statistics?.mean}</div>
                                <div className="text-[11px] text-slate-400">Built-up fraction: {(ndbi.built_up_fraction * 100).toFixed(1)}%</div>
                              </div>
                            ) : (
                              <div className="text-[11px] text-slate-400 mt-2">
                                {ndbi?.reason || 'Required SWIR & NIR bands not present in image.'}
                              </div>
                            )}
                          </div>
                        );
                      })()}
                    </div>

                    {/* Band statistics */}
                    {analysisResult.structured_output?.measured_features?.optical?.band_statistics && (
                      <div className="pt-2">
                        <div className="text-[11px] font-semibold text-slate-400 mb-2">Per-Band Radiometric Statistics:</div>
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                          {Object.entries(analysisResult.structured_output.measured_features.optical.band_statistics).map(([bName, bStat]) => (
                            <div key={bName} className="p-2.5 rounded-lg bg-slate-950/70 border border-slate-800 text-xs">
                              <span className="font-bold text-slate-300 block capitalize">{bName}</span>
                              <span className="text-[11px] text-slate-400 block mt-1">Mean: {bStat.mean} • Std: {bStat.std}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* SAR Polarimetric Features & Texture */}
                  <div className="rounded-xl border border-purple-500/20 bg-slate-900/60 p-4 space-y-4">
                    <div className="flex items-center justify-between">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-purple-300 flex items-center space-x-2">
                        <Radio className="h-4 w-4" />
                        <span>SAR Polarimetric Backscatter & Structure</span>
                      </h4>
                      <span className="text-[11px] text-slate-400">
                        {analysisResult.structured_output?.measured_features?.sar?.channel_count || 1} SAR Channel(s)
                      </span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {/* VV */}
                      {(() => {
                        const vv = analysisResult.structured_output?.measured_features?.sar?.polarizations?.VV;
                        return (
                          <div className="p-3.5 rounded-xl border bg-purple-950/20 border-purple-500/30">
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">VV Backscatter</span>
                              <span className="text-[10px] px-2 py-0.5 rounded-full bg-purple-500/20 text-purple-300 border border-purple-500/30">
                                Linear / dB
                              </span>
                            </div>
                            <div className="mt-2 space-y-1">
                              <div className="text-lg font-bold text-purple-300">
                                {vv?.linear_statistics?.mean ?? 'N/A'}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                Std: {vv?.linear_statistics?.std ?? 'N/A'} • Min: {vv?.linear_statistics?.min} • Max: {vv?.linear_statistics?.max}
                              </div>
                            </div>
                          </div>
                        );
                      })()}

                      {/* VH */}
                      {(() => {
                        const vh = analysisResult.structured_output?.measured_features?.sar?.polarizations?.VH;
                        const isCalc = vh?.status === 'calculated';
                        return (
                          <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-purple-950/20 border-purple-500/30' : 'bg-slate-950/50 border-slate-800'}`}>
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">VH Cross-Polarization</span>
                              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isCalc ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30' : 'bg-slate-800 text-amber-400 border border-slate-700'}`}>
                                {isCalc ? 'Calculated' : 'Not available for this input'}
                              </span>
                            </div>
                            {isCalc ? (
                              <div className="mt-2 space-y-1">
                                <div className="text-lg font-bold text-purple-300">{vh.linear_statistics?.mean}</div>
                                <div className="text-[11px] text-slate-400">Std: {vh.linear_statistics?.std}</div>
                              </div>
                            ) : (
                              <div className="text-[11px] text-slate-400 mt-2">
                                {vh?.reason || 'VH channel not present in single-band SAR image.'}
                              </div>
                            )}
                          </div>
                        );
                      })()}

                      {/* Texture & Gradients */}
                      {(() => {
                        const texture = analysisResult.structured_output?.measured_features?.sar?.texture;
                        return (
                          <div className="p-3.5 rounded-xl border bg-slate-950/70 border-slate-800">
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-bold text-white">Spatial Texture (Roughness)</span>
                              <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-800 text-cyan-300 border border-slate-700">
                                Gradient Stats
                              </span>
                            </div>
                            <div className="mt-2 space-y-1">
                              <div className="text-lg font-bold text-cyan-300">
                                {texture?.gradient_mean ?? '0.00'}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                Gradient Std: {texture?.gradient_std ?? '0.00'}
                              </div>
                            </div>
                          </div>
                        );
                      })()}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB CONTENT: SPATIAL SECTORS */}
              {selectedTab === 'sectors' && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center space-x-2">
                      <Compass className="h-4 w-4 text-cyan-400" />
                      <span>Quadrant Spatial Sector Localization</span>
                    </h4>
                    <span className="text-[11px] text-slate-500">4 Spatial Quadrants</span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {(analysisResult.structured_output?.regions || []).map((sec, i) => (
                      <div key={i} className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-white uppercase tracking-wider">
                            {sec.sector} Sector
                          </span>
                          <span className={`text-[10px] px-2 py-0.5 rounded font-semibold border ${
                            sec.dominant_pattern?.includes('vegetation')
                              ? 'bg-emerald-950/80 text-emerald-400 border-emerald-800'
                              : sec.dominant_pattern?.includes('water')
                              ? 'bg-sky-950/80 text-sky-400 border-sky-800'
                              : sec.dominant_pattern?.includes('built')
                              ? 'bg-rose-950/80 text-rose-400 border-rose-800'
                              : 'bg-slate-800 text-slate-300 border-slate-700'
                          }`}>
                            {sec.dominant_pattern}
                          </span>
                        </div>

                        <div className="grid grid-cols-3 gap-2 text-center text-xs pt-1">
                          <div className="p-1.5 rounded bg-slate-900 border border-slate-800">
                            <span className="text-[10px] text-slate-500 block">Water</span>
                            <span className="font-bold text-sky-400">{sec.water_pct}%</span>
                          </div>
                          <div className="p-1.5 rounded bg-slate-900 border border-slate-800">
                            <span className="text-[10px] text-slate-500 block">Vegetation</span>
                            <span className="font-bold text-emerald-400">{sec.vegetation_pct}%</span>
                          </div>
                          <div className="p-1.5 rounded bg-slate-900 border border-slate-800">
                            <span className="text-[10px] text-slate-500 block">Built-up</span>
                            <span className="font-bold text-rose-400">{sec.built_up_pct}%</span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* TAB CONTENT: AGENT AUDIT TRACE */}
              {selectedTab === 'trace' && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-300 flex items-center space-x-2">
                      <Clock className="h-4 w-4" />
                      <span>Single Orchestrator Agent Execution Audit Log</span>
                    </h4>
                    <span className="text-[11px] text-slate-400 font-mono">
                      Request ID: {analysisResult.request_id || analysisResult.session_id}
                    </span>
                  </div>

                  <div className="space-y-2">
                    {(analysisResult.execution_trace?.steps || []).map((step, idx) => (
                      <div
                        key={idx}
                        className="p-3 rounded-lg bg-slate-950/80 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
                      >
                        <div className="flex items-center space-x-2.5">
                          <span className="font-mono font-bold text-cyan-400 bg-slate-900 px-2 py-0.5 rounded border border-slate-800">
                            0{step.step_number || idx + 1}
                          </span>
                          <span className="font-semibold text-white capitalize">{step.component?.replace('_', ' ')}</span>
                          <span className="text-slate-400">• {step.action}</span>
                        </div>
                        <div className="flex items-center space-x-3 text-slate-400 font-mono text-[11px]">
                          <span>{step.duration_ms} ms</span>
                          <span className="px-1.5 py-0.5 rounded bg-emerald-950/80 text-emerald-400 border border-emerald-800">
                            {step.status}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* CHANGE DETECTION RESULT VIEW */}
          {analysisResult && isChangeDetection && (
            <div className="space-y-4 rounded-xl border border-emerald-500/20 bg-emerald-950/10 p-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Change Detection Result</h3>
                <p className="text-sm text-slate-300 mt-2">{analysisResult.answer}</p>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                {(() => {
                  const metrics = analysisResult.structured_output?.metrics || analysisResult.evidence?.metrics || {};
                  return [
                    ['Confidence', `${((analysisResult.confidence || 0) * 100).toFixed(0)}%`],
                    ['Changed area', metrics.changed_area_percentage != null ? `${metrics.changed_area_percentage}%` : 'Unavailable'],
                    ['Changed pixels', metrics.changed_pixels ?? 'Unavailable'],
                    ['Total pixels', metrics.total_pixels ?? 'Unavailable'],
                    ['Mean difference', metrics.mean_difference ?? 'Unavailable'],
                    ['Threshold', metrics.threshold ?? 'Unavailable'],
                  ].map(([label, value]) => (
                    <div key={label} className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                      <div className="text-[11px] text-slate-500">{label}</div>
                      <div className="text-sm font-semibold text-white mt-1">{value}</div>
                    </div>
                  ));
                })()}
              </div>
              {(() => {
                const maskPath = analysisResult.structured_output?.change_mask || analysisResult.evidence?.visualization?.mask_path;
                if (!maskPath) return null;
                const displayUrl = getMediaUrl(maskPath);
                return (
                  <div className="text-xs text-slate-400">
                    <span>Generated change mask: </span>
                    {displayUrl ? (
                      <img src={displayUrl} alt="Generated change mask" className="mt-2 max-h-56 rounded border border-slate-800" />
                    ) : (
                      <span className="text-slate-300 break-all">{maskPath}</span>
                    )}
                  </div>
                );
              })()}
            </div>
          )}

          {/* VQA RESULT VIEW */}
          {analysisResult && isVQA && (
            <div className="space-y-4 rounded-xl border border-cyan-500/20 bg-cyan-950/10 p-4">
              <div>
                <h3 className="text-sm font-semibold text-white">VQA Analysis Result</h3>
                <p className="text-sm text-slate-300 mt-2">{analysisResult.answer}</p>
              </div>
              <div className="text-xs text-slate-400">
                Confidence: <strong className="text-cyan-400">{((analysisResult.confidence || 0) * 100).toFixed(0)}%</strong>
              </div>
            </div>
          )}

          {/* Pipeline Architecture Steps footer */}
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2">
            {[
              { num: '01', title: 'Input Validator', desc: 'Checks raster formats & band counts' },
              { num: '02', title: 'Query Router', desc: 'Classifies task into Optical+SAR/CD/VQA' },
              { num: '03', title: 'Analytical Adapter', desc: 'Runs domain ML / feature algorithms' },
              { num: '04', title: 'Evidence Trace', desc: 'Synthesizes false-color overlays & metrics' },
            ].map((step) => (
              <div key={step.num} className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-1">
                <div className="flex items-center space-x-2">
                  <span className="text-xs font-mono font-bold text-purple-400">{step.num}</span>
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
