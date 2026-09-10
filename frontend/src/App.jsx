import React, { useState, useEffect } from 'react';
import { apiService } from './services/api';
import {
  Satellite,
  Activity,
  Layers,
  Sparkles,
  AlertCircle,
  ArrowRight,
  Radio,
  FileSearch,
  GitCompare,
  Zap,
  Upload,
  Image as ImageIcon,
  Check,
  ChevronRight,
  HelpCircle,
  Sliders,
  Bot,
  MessageSquare,
  LayoutDashboard
} from 'lucide-react';
import AgentDecisionCard from './components/AgentDecisionCard';
import SpecialistResultView from './components/SpecialistResultView';
import ChatView from './components/ChatView';

const AUTO_DEMO_QUESTIONS = [
  { text: 'Is there water present in this area?', tag: 'VQA • 1 Image', target: 'vqa' },
  { text: 'What type of land cover is visible in this image?', tag: 'VQA • 1 Image', target: 'vqa' },
  { text: 'Analyze vegetation, water and built-up regions using both images.', tag: 'Optical+SAR • 2 Images', target: 'optical_sar' },
  { text: 'What changed between these images?', tag: 'Change Detection • 2 Images', target: 'change' },
  { text: 'Compare these two dates and identify differences.', tag: 'Change Detection • 2 Images', target: 'change' },
  { text: 'Describe this scene in detail.', tag: 'Captioning • 1 Image', target: 'captioning' }
];

function App() {
  const [presentationMode, setPresentationMode] = useState('chat'); // 'chat' (default) | 'original'
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState(null);
  const [query, setQuery] = useState('Is there water present in this area?');
  const [selectedPreset, setSelectedPreset] = useState('auto');
  const [bigearthnetStatus, setBigearthnetStatus] = useState(null);
  const [vqaStatus, setVqaStatus] = useState(null);

  // Chat history state
  const [messages, setMessages] = useState([]);

  // Auto / Generic Image States
  const [image1File, setImage1File] = useState(null);
  const [image2File, setImage2File] = useState(null);
  const [image1Preview, setImage1Preview] = useState(null);
  const [image2Preview, setImage2Preview] = useState(null);

  // Change Detection Image States (for manual override in Original View)
  const [t1File, setT1File] = useState(null);
  const [t2File, setT2File] = useState(null);
  const [t1Preview, setT1Preview] = useState(null);
  const [t2Preview, setT2Preview] = useState(null);

  // Optical + SAR Image States (for manual override in Original View)
  const [opticalFile, setOpticalFile] = useState(null);
  const [sarFile, setSarFile] = useState(null);
  const [opticalPreview, setOpticalPreview] = useState(null);
  const [sarPreview, setSarPreview] = useState(null);

  // VQA Image State (for manual override in Original View)
  const [vqaFile, setVqaFile] = useState(null);
  const [vqaPreview, setVqaPreview] = useState(null);

  // Analysis Lifecycle States
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);

  const isAuto = selectedPreset === 'auto';
  const isChangeDetection = selectedPreset === 'change';
  const isOpticalSAR = selectedPreset === 'optical_sar';
  const isVQA = selectedPreset === 'vqa';

  // Preview generators for Auto / Primary images
  useEffect(() => {
    if (!image1File) { setImage1Preview(null); return undefined; }
    const url = URL.createObjectURL(image1File);
    setImage1Preview(url);
    return () => URL.revokeObjectURL(url);
  }, [image1File]);

  useEffect(() => {
    if (!image2File) { setImage2Preview(null); return undefined; }
    const url = URL.createObjectURL(image2File);
    setImage2Preview(url);
    return () => URL.revokeObjectURL(url);
  }, [image2File]);

  // Preview generators for manual modes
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
  };

  const getActiveFiles = () => {
    if (presentationMode === 'chat' || isAuto) {
      const files = [];
      if (image1File) files.push(image1File);
      if (image2File) files.push(image2File);
      return files;
    }
    if (isOpticalSAR) {
      return opticalFile && sarFile ? [opticalFile, sarFile] : [];
    }
    if (isChangeDetection) {
      return t1File && t2File ? [t1File, t2File] : [];
    }
    if (isVQA) {
      return vqaFile ? [vqaFile] : [];
    }
    return [];
  };

  const handleRunAnalysis = async (queryText) => {
    const activeQuery = (queryText || query).trim();
    if (!activeQuery) return;

    const filesToUpload = getActiveFiles();
    if (filesToUpload.length === 0) {
      const errMsg = 'Please upload at least 1 satellite image before analyzing.';
      setAnalysisError(errMsg);
      return;
    }

    const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsgId = 'user-' + Date.now();
    const agentMsgId = 'agent-' + (Date.now() + 1);

    // Append user message immediately
    const newUserMsg = {
      id: userMsgId,
      sender: 'user',
      text: activeQuery,
      timestamp,
      imageCount: filesToUpload.length,
      image1Preview,
      image2Preview
    };

    setMessages((prev) => [...prev, newUserMsg]);
    setAnalysisLoading(true);
    setAnalysisError(null);

    try {
      const result = await apiService.analyzeUpload(activeQuery, filesToUpload);
      setAnalysisResult(result);

      const newAgentMsg = {
        id: agentMsgId,
        sender: 'agent',
        text: result.answer,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        result,
        image1Preview,
        image2Preview,
        originalQuery: activeQuery
      };
      setMessages((prev) => [...prev, newAgentMsg]);
    } catch (err) {
      const errMsg =
        err.response?.data?.detail || err.message || 'The analysis request failed. Check server logs.';
      setAnalysisError(errMsg);

      const errorAgentMsg = {
        id: agentMsgId,
        sender: 'agent',
        error: errMsg,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        originalQuery: activeQuery
      };
      setMessages((prev) => [...prev, errorAgentMsg]);
    } finally {
      setAnalysisLoading(false);
    }
  };

  const handleNewAnalysis = () => {
    setImage1File(null);
    setImage2File(null);
    setT1File(null);
    setT2File(null);
    setOpticalFile(null);
    setSarFile(null);
    setVqaFile(null);
    setMessages([]);
    setAnalysisResult(null);
    setAnalysisError(null);
    setQuery('Is there water present in this area?');
  };

  const handleClearChat = () => {
    setMessages([]);
    setAnalysisResult(null);
    setAnalysisError(null);
  };

  const presets = [
    {
      id: 'auto',
      title: 'Auto (Agent Orchestrator)',
      icon: Sparkles,
      tag: 'Autonomous Intent (Default)',
      color: 'border-blue-300 bg-blue-50/40 text-blue-900',
      badge: 'bg-blue-100 text-blue-800 border-blue-200',
      query: 'Is there water present in this area?',
      desc: 'Autonomous Agent Controller inspects query semantics, modality signals, and image count to select the specialist tool.'
    },
    {
      id: 'vqa',
      title: 'Remote-Sensing VQA (Manual)',
      icon: FileSearch,
      tag: 'Single Optical / GeoTIFF',
      color: 'border-sky-300 bg-sky-50/40 text-sky-900',
      badge: 'bg-sky-100 text-sky-800 border-sky-200',
      query: 'What type of land cover is visible in this image?',
      desc: 'Grounds natural language questions on single satellite rasters using Remote-Sensing Vision-Language Models.'
    },
    {
      id: 'optical_sar',
      title: 'Optical + SAR Analysis (Manual)',
      icon: Radio,
      tag: 'Multimodal Fusion',
      color: 'border-purple-300 bg-purple-50/40 text-purple-900',
      badge: 'bg-purple-100 text-purple-800 border-purple-200',
      query: 'Analyze vegetation, water and built-up regions using both images.',
      desc: 'Fuses high-resolution optical spectral reflectance with all-weather SAR radar backscatter and texture.'
    },
    {
      id: 'change',
      title: 'Bi-Temporal Change (Manual)',
      icon: GitCompare,
      tag: 'T1 + T2 Temporal Pair',
      color: 'border-emerald-300 bg-emerald-50/40 text-emerald-900',
      badge: 'bg-emerald-100 text-emerald-800 border-emerald-200',
      query: 'What changed between these images?',
      desc: 'Detects structural, vegetative, and surface changes across calibrated multi-epoch imagery.'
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
      try {
        const vqStatus = await apiService.getVQAStatus();
        setVqaStatus(vqStatus);
      } catch {
        setVqaStatus(null);
      }
    } catch {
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
    <div className="min-h-screen bg-[#F7F9FC] text-[#172033] flex flex-col font-sans">
      {/* Top Navigation */}
      <header className="border-b border-slate-200 bg-white/90 backdrop-blur-md sticky top-0 z-50 shadow-2xs">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-2">
          {/* Logo & Subtitle */}
          <div className="flex items-center space-x-3">
            <div className="h-10 w-10 rounded-xl bg-blue-600 flex items-center justify-center shadow-sm text-white">
              <Satellite className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-bold text-lg text-slate-900">
                  SatQuery AI
                </span>
                <span className="text-[10px] uppercase tracking-wider font-bold px-2 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200">
                  Judge Demo v0.1.0
                </span>
              </div>
              <p className="text-xs text-slate-500 hidden md:block">
                Interactive Vision-Language Assistant for Remote Sensing
              </p>
            </div>
          </div>

          {/* Center Mode Switcher Toggle: Chat View vs Original View */}
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200 shadow-inner">
            <button
              type="button"
              onClick={() => setPresentationMode('chat')}
              className={`flex items-center space-x-1.5 px-3.5 py-1.5 rounded-lg text-xs font-bold transition-all ${
                presentationMode === 'chat'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" />
              <span>Chat View</span>
            </button>
            <button
              type="button"
              onClick={() => setPresentationMode('original')}
              className={`flex items-center space-x-1.5 px-3.5 py-1.5 rounded-lg text-xs font-bold transition-all ${
                presentationMode === 'original'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
              }`}
            >
              <LayoutDashboard className="h-3.5 w-3.5" />
              <span>Original View</span>
            </button>
          </div>

          {/* Status Badges */}
          <div className="flex items-center space-x-2">
            {vqaStatus && (
              <div
                title={`VQA Model: ${vqaStatus.model_name} | Device: ${vqaStatus.device}`}
                className={`hidden lg:flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border ${
                  vqaStatus.mock_mode === false
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                    : 'bg-amber-50 border-amber-200 text-amber-800'
                }`}
              >
                <span className={`h-2 w-2 rounded-full ${vqaStatus.mock_mode === false ? 'bg-emerald-500' : 'bg-amber-500'}`}></span>
                <span>
                  VQA: {vqaStatus.mock_mode === false ? 'SmolVLM 256M (Real CPU)' : 'Demo / Mock'}
                </span>
              </div>
            )}
            {bigearthnetStatus && (
              <div
                title={bigearthnetStatus.details}
                className="hidden xl:flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border bg-slate-50 border-slate-200 text-slate-700"
              >
                <Layers className="h-3.5 w-3.5 text-blue-600" />
                <span>
                  BigEarthNet: {bigearthnetStatus.status === 'imagery_available' ? (
                    <span className="text-emerald-700">Connected</span>
                  ) : (
                    <span className="text-blue-700">Standby</span>
                  )}
                </span>
              </div>
            )}
            <button
              onClick={checkBackendHealth}
              title="Click to re-check backend status"
              className="flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-semibold border border-slate-200 bg-white hover:bg-slate-50 shadow-2xs transition-all"
            >
              {healthLoading ? (
                <div className="flex items-center space-x-2 text-amber-600">
                  <Activity className="h-3.5 w-3.5 animate-spin" />
                  <span className="hidden sm:inline">Connecting...</span>
                </div>
              ) : health ? (
                <div className="flex items-center space-x-2 text-emerald-700">
                  <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                  </span>
                  <span className="hidden sm:inline">Backend Live (v{health.version})</span>
                </div>
              ) : (
                <div className="flex items-center space-x-2 text-rose-600">
                  <AlertCircle className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Backend Offline</span>
                </div>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {/* PRESENTATION MODE 1: CHAT VIEW (DEFAULT CONVERSATIONAL INTERFACE)   */}
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {presentationMode === 'chat' && (
          <ChatView
            messages={messages}
            query={query}
            setQuery={setQuery}
            analysisLoading={analysisLoading}
            onSendMessage={handleRunAnalysis}
            onRetryMessage={(retryQuery) => handleRunAnalysis(retryQuery)}
            onNewAnalysis={handleNewAnalysis}
            onClearChat={handleClearChat}
            image1File={image1File}
            image2File={image2File}
            image1Preview={image1Preview}
            image2Preview={image2Preview}
            setImage1File={setImage1File}
            setImage2File={setImage2File}
          />
        )}

        {/* ═══════════════════════════════════════════════════════════════════ */}
        {/* PRESENTATION MODE 2: ORIGINAL ANALYSIS VIEW (FALLBACK INTERFACE)     */}
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {presentationMode === 'original' && (
          <div className="space-y-8 text-left">
            {/* Hero Section */}
            <section className="text-center py-2 space-y-3">
              <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-blue-50 border border-blue-200 text-xs text-blue-800 font-semibold shadow-2xs">
                <Bot className="h-3.5 w-3.5 text-blue-600" />
                <span>Original Analysis Mode • Multi-Modal Earth Observation Dashboard</span>
              </div>

              <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-slate-900 max-w-3xl mx-auto leading-tight">
                Agentic Remote-Sensing{' '}
                <span className="text-blue-600">
                  Intelligence Assistant
                </span>
              </h1>
            </section>

            {/* Workflow Mode Selector Grid */}
            <section className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-bold text-slate-600 uppercase tracking-wider flex items-center space-x-2">
                  <Sliders className="h-4 w-4 text-blue-600" />
                  <span>Analysis Mode</span>
                </h2>
                <span className="text-xs text-slate-500">
                  Active mode: <strong className="text-blue-700">{presets.find(p => p.id === selectedPreset)?.title}</strong>
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {presets.map((item) => {
                  const Icon = item.icon;
                  const isSelected = selectedPreset === item.id;
                  return (
                    <div
                      key={item.id}
                      onClick={() => {
                        setSelectedPreset(item.id);
                        setQuery(item.query);
                      }}
                      className={`cursor-pointer rounded-2xl p-4 border transition-all duration-200 bg-white ${
                        isSelected ? 'ring-2 ring-blue-600 border-blue-400 shadow-md scale-[1.01]' : 'border-slate-200 hover:border-blue-300 hover:shadow-sm'
                      } relative flex flex-col justify-between`}
                    >
                      <div className="space-y-2.5">
                        <div className="flex items-center justify-between">
                          <div className="p-2 rounded-xl bg-slate-50 border border-slate-200 text-blue-600">
                            <Icon className="h-4 w-4" />
                          </div>
                          <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${item.badge}`}>
                            {item.tag}
                          </span>
                        </div>

                        <h3 className="text-sm font-bold text-slate-900 flex items-center justify-between">
                          <span>{item.title}</span>
                          {isSelected && <Check className="h-4 w-4 text-blue-600" />}
                        </h3>
                        <p className="text-xs text-slate-600 leading-relaxed">
                          {item.desc}
                        </p>
                      </div>

                      <div className="mt-3 pt-2.5 border-t border-slate-100 flex items-center justify-between text-xs font-semibold text-slate-500">
                        <span>{isSelected ? 'Active Mode' : 'Select'}</span>
                        <ArrowRight className="h-3.5 w-3.5" />
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Main Interactive Workspace Container */}
            <section className="rounded-2xl bg-white border border-slate-200 p-6 space-y-6 shadow-sm">
              {/* Workspace Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-100 pb-4">
                <div>
                  <h2 className="text-base font-bold text-slate-900 flex items-center space-x-2">
                    <Zap className="h-4 w-4 text-blue-600" />
                    <span>
                      {isAuto && 'Auto (Agent Orchestrator) — Image Input & Query'}
                      {isOpticalSAR && 'Manual Override: Optical + SAR Multimodal Upload'}
                      {isChangeDetection && 'Manual Override: Bi-Temporal Change Detection Upload'}
                      {isVQA && 'Manual Override: Single Image RS-VQA Upload'}
                    </span>
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {isAuto
                      ? 'Upload 1 image for VQA/Captioning, or 2 images for Optical+SAR or Change Detection.'
                      : 'Formats: PNG, JPG, JPEG, TIFF/GeoTIFF (RGB or Multispectral, Single or Dual-pol SAR)'}
                  </p>
                </div>
                <div className="flex items-center space-x-2">
                  <span className="text-xs px-2.5 py-1 rounded-md bg-blue-50 border border-blue-200 text-blue-800 font-mono font-semibold">
                    {isAuto ? 'Router: Autonomous Intent Detection' : `Router: Manual Override (${selectedPreset})`}
                  </span>
                </div>
              </div>

              {/* 1. AUTO (AGENT) UPLOAD WORKFLOW */}
              {isAuto && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* Image 1 Card (Primary / Single / Optical / T1) */}
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold uppercase tracking-wider text-blue-700 flex items-center space-x-1.5">
                          <ImageIcon className="h-3.5 w-3.5" />
                          <span>1. Primary Satellite Image</span>
                        </span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-blue-100 text-blue-800 border border-blue-200">
                          Required
                        </span>
                      </div>

                      <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                        image1File
                          ? 'border-blue-500 bg-blue-50/50'
                          : 'border-slate-300 hover:border-blue-400 bg-white hover:bg-slate-50'
                      }`}>
                        <Upload className="h-6 w-6 text-blue-600 mx-auto mb-2" />
                        <span className="text-xs font-bold text-slate-800 block truncate">
                          {image1File ? image1File.name : 'Choose Image 1 (PNG, JPG, TIFF/GeoTIFF)'}
                        </span>
                        <span className="text-xs text-slate-500 block mt-1">
                          {image1File ? `${(image1File.size / 1024).toFixed(1)} KB` : 'Drop single image for VQA, or Optical/T1 image'}
                        </span>
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                          onChange={handleImageSelection(setImage1File)}
                          className="sr-only"
                        />
                      </label>

                      {image1Preview && (
                        <div className="rounded-lg border border-slate-200 bg-white p-2 space-y-1">
                          <div className="text-[10px] text-slate-500 font-medium">Image 1 Preview:</div>
                          <img
                            src={image1Preview}
                            alt="Image 1 Preview"
                            className="h-36 w-full object-contain rounded bg-slate-50 border border-slate-100"
                          />
                        </div>
                      )}
                    </div>

                    {/* Image 2 Card (Optional Secondary / SAR / T2) */}
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold uppercase tracking-wider text-purple-700 flex items-center space-x-1.5">
                          <Radio className="h-3.5 w-3.5" />
                          <span>2. Secondary Satellite Image</span>
                        </span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-slate-200 text-slate-700 border border-slate-300">
                          Optional (2-Image Tasks)
                        </span>
                      </div>

                      <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                        image2File
                          ? 'border-purple-500 bg-purple-50/50'
                          : 'border-slate-300 hover:border-purple-400 bg-white hover:bg-slate-50'
                      }`}>
                        <Upload className="h-6 w-6 text-purple-600 mx-auto mb-2" />
                        <span className="text-xs font-bold text-slate-800 block truncate">
                          {image2File ? image2File.name : 'Choose Image 2 (SAR Radar or Time 2)'}
                        </span>
                        <span className="text-xs text-slate-500 block mt-1">
                          {image2File ? `${(image2File.size / 1024).toFixed(1)} KB` : 'Leave empty for VQA, or add for Optical+SAR / Change'}
                        </span>
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                          onChange={handleImageSelection(setImage2File)}
                          className="sr-only"
                        />
                      </label>

                      {image2Preview && (
                        <div className="rounded-lg border border-slate-200 bg-white p-2 space-y-1">
                          <div className="text-[10px] text-slate-500 font-medium">Image 2 Preview:</div>
                          <img
                            src={image2Preview}
                            alt="Image 2 Preview"
                            className="h-36 w-full object-contain rounded bg-slate-50 border border-slate-100"
                          />
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Quick Prompt Selector for Auto Mode */}
                  <div className="space-y-2 pt-1">
                    <div className="text-xs font-bold text-slate-700 flex items-center space-x-1.5">
                      <HelpCircle className="h-3.5 w-3.5 text-blue-600" />
                      <span>Sample Natural-Language Queries (Click to test Agent Routing)</span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2">
                      {AUTO_DEMO_QUESTIONS.map((item, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setQuery(item.text)}
                          className={`text-xs p-2.5 rounded-lg border text-left transition-all flex flex-col justify-between space-y-1.5 ${
                            query === item.text
                              ? 'bg-blue-50 text-blue-900 border-blue-400 ring-1 ring-blue-300 font-semibold shadow-2xs'
                              : 'bg-white text-slate-800 border-slate-200 hover:bg-slate-50 hover:border-slate-300'
                          }`}
                        >
                          <div className="flex items-start space-x-1.5">
                            <ChevronRight className="h-3.5 w-3.5 mt-0.5 shrink-0 text-blue-600" />
                            <span>{item.text}</span>
                          </div>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200 self-start">
                            {item.tag}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* 2. MANUAL OVERRIDE: OPTICAL + SAR UPLOAD WORKFLOW */}
              {isOpticalSAR && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold uppercase tracking-wider text-blue-700 flex items-center space-x-1.5">
                          <ImageIcon className="h-3.5 w-3.5" />
                          <span>1. Optical Satellite Image</span>
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-slate-200 text-slate-700 border border-slate-300">
                          RGB / Multi-band
                        </span>
                      </div>

                      <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                        opticalFile
                          ? 'border-blue-500 bg-blue-50/50'
                          : 'border-slate-300 hover:border-blue-400 bg-white hover:bg-slate-50'
                      }`}>
                        <Upload className="h-6 w-6 text-blue-600 mx-auto mb-2" />
                        <span className="text-xs font-bold text-slate-800 block truncate">
                          {opticalFile ? opticalFile.name : 'Choose Optical Image (PNG, JPG, TIFF)'}
                        </span>
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                          onChange={handleImageSelection(setOpticalFile)}
                          className="sr-only"
                        />
                      </label>

                      {opticalPreview && (
                        <div className="rounded-lg border border-slate-200 bg-white p-2 space-y-1">
                          <img src={opticalPreview} alt="Optical Preview" className="h-36 w-full object-contain rounded bg-slate-50" />
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold uppercase tracking-wider text-purple-700 flex items-center space-x-1.5">
                          <Radio className="h-3.5 w-3.5" />
                          <span>2. SAR Satellite Image</span>
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-slate-200 text-slate-700 border border-slate-300">
                          VV / VH / Grayscale
                        </span>
                      </div>

                      <label className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                        sarFile
                          ? 'border-purple-500 bg-purple-50/50'
                          : 'border-slate-300 hover:border-purple-400 bg-white hover:bg-slate-50'
                      }`}>
                        <Upload className="h-6 w-6 text-purple-600 mx-auto mb-2" />
                        <span className="text-xs font-bold text-slate-800 block truncate">
                          {sarFile ? sarFile.name : 'Choose SAR Image (PNG, JPG, TIFF)'}
                        </span>
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                          onChange={handleImageSelection(setSarFile)}
                          className="sr-only"
                        />
                      </label>

                      {sarPreview && (
                        <div className="rounded-lg border border-slate-200 bg-white p-2 space-y-1">
                          <img src={sarPreview} alt="SAR Preview" className="h-36 w-full object-contain rounded bg-slate-50" />
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* 3. MANUAL OVERRIDE: CHANGE DETECTION UPLOAD WORKFLOW */}
              {isChangeDetection && (
                <div className="space-y-4 rounded-xl border border-emerald-200 bg-emerald-50/30 p-4">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {[
                      { label: 'T1 — Earlier Satellite Image', file: t1File, setter: setT1File, preview: t1Preview },
                      { label: 'T2 — Later Satellite Image', file: t2File, setter: setT2File, preview: t2Preview },
                    ].map(({ label, file, setter, preview }) => (
                      <div key={label} className="space-y-2">
                        <label
                          className={`cursor-pointer rounded-xl border p-4 transition-colors block ${file
                            ? 'border-emerald-500 bg-emerald-50/70'
                            : 'border-slate-300 bg-white hover:border-emerald-400'}`}
                        >
                          <span className="text-xs font-bold text-slate-800 block">{label}</span>
                          <span className="text-xs text-slate-500 block mt-2 truncate font-mono">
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
                          <div className="rounded-lg border border-slate-200 bg-white p-2">
                            <img src={preview} alt={label} className="h-28 w-full object-contain rounded bg-slate-50" />
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* 4. MANUAL OVERRIDE: VQA UPLOAD WORKFLOW */}
              {isVQA && (
                <div className="space-y-4 rounded-xl border border-blue-200 bg-blue-50/30 p-5">
                  <div className="space-y-2">
                    <label
                      className={`cursor-pointer block border-2 border-dashed rounded-xl p-5 text-center transition-all ${
                        vqaFile
                          ? 'border-blue-500 bg-blue-50/60'
                          : 'border-slate-300 hover:border-blue-400 bg-white hover:bg-slate-50'
                      }`}
                    >
                      <Upload className="h-6 w-6 text-blue-600 mx-auto mb-2" />
                      <span className="text-xs font-bold text-slate-800 block truncate">
                        {vqaFile ? vqaFile.name : 'Choose Satellite Image (PNG, JPG, TIFF/GeoTIFF)'}
                      </span>
                      <input
                        type="file"
                        accept="image/png,image/jpeg,image/tiff,.tif,.tiff,.jpg,.jpeg"
                        onChange={handleImageSelection(setVqaFile)}
                        className="sr-only"
                      />
                    </label>

                    {vqaPreview && (
                      <div className="rounded-xl border border-slate-200 bg-white p-3 space-y-2">
                        <img src={vqaPreview} alt="VQA Input Preview" className="h-44 w-full object-contain rounded-lg bg-slate-50 border border-slate-100" />
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Query Input & Action Bar */}
              <div className="space-y-3 pt-2">
                <label className="text-xs font-bold text-slate-700 block flex items-center justify-between">
                  <span>Natural Language Query</span>
                  {isAuto && <span className="text-blue-600 text-xs font-medium">Auto Agent intent classification enabled</span>}
                </label>
                <div className="flex flex-col sm:flex-row gap-3">
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="e.g. Is there water present in this area? OR Analyze vegetation, water and built-up regions."
                    className="flex-1 bg-white border border-slate-300 rounded-xl px-4 py-3 text-sm text-slate-900 placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all shadow-2xs"
                  />
                  <button
                    disabled={
                      !query.trim() ||
                      analysisLoading ||
                      (isAuto && !image1File && !image2File) ||
                      (isOpticalSAR && (!opticalFile || !sarFile)) ||
                      (isChangeDetection && (!t1File || !t2File)) ||
                      (isVQA && !vqaFile)
                    }
                    onClick={() => handleRunAnalysis()}
                    className="px-8 py-3.5 rounded-xl font-bold text-sm bg-blue-600 hover:bg-blue-700 text-white shadow-sm disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center space-x-2"
                  >
                    {analysisLoading ? <Activity className="h-4 w-4 animate-spin" /> : <Zap className="h-4 w-4" />}
                    <span>
                      {analysisLoading ? 'Agent Orchestrating...' : 'ANALYZE'}
                    </span>
                  </button>
                </div>
              </div>

              {/* Error Banner */}
              {analysisError && (
                <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
                  <AlertCircle className="h-5 w-5 shrink-0 text-rose-600" />
                  <div className="space-y-1">
                    <div className="font-bold">Analysis Error</div>
                    <div>{analysisError}</div>
                  </div>
                </div>
              )}

              {/* ═══════════════════════════════════════════════════════════════════ */}
              {/* AGENT DECISION CARD (RENDERED FOR RECENT RESULT)                    */}
              {/* ═══════════════════════════════════════════════════════════════════ */}
              {analysisResult && analysisResult.agent_decision && (
                <AgentDecisionCard decision={analysisResult.agent_decision} />
              )}

              {/* ═══════════════════════════════════════════════════════════════════ */}
              {/* SPECIALIST RESULT VIEW                                              */}
              {/* ═══════════════════════════════════════════════════════════════════ */}
              {analysisResult && (
                <SpecialistResultView
                  result={analysisResult}
                  image1Preview={image1Preview || opticalPreview || vqaPreview || t1Preview}
                  image2Preview={image2Preview || sarPreview || t2Preview}
                  image1File={image1File || opticalFile || vqaFile || t1File}
                  image2File={image2File || sarFile || t2File}
                />
              )}

              {/* Pipeline Architecture Steps footer */}
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2">
                {[
                  { num: '01', title: 'Input Validator', desc: 'Checks raster formats & band counts' },
                  { num: '02', title: 'Query Router', desc: 'Classifies task into Optical+SAR/CD/VQA' },
                  { num: '03', title: 'Specialist Adapter', desc: 'Runs domain ML / feature algorithms' },
                  { num: '04', title: 'Evidence Trace', desc: 'Synthesizes overlays, metrics & reasons' },
                ].map((step) => (
                  <div key={step.num} className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
                    <div className="flex items-center space-x-2">
                      <span className="text-xs font-mono font-bold text-blue-600">{step.num}</span>
                      <span className="text-xs font-bold text-slate-900">{step.title}</span>
                    </div>
                    <p className="text-xs text-slate-500">{step.desc}</p>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-6 text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>SatQuery AI • Remote-Sensing Vision-Language Assistant MVP</span>
          <span>FastAPI + PyTorch + SmolVLM + Rasterio + React + Vite + Tailwind CSS</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
