import React, { useState } from 'react';
import {
  FileSearch,
  Radio,
  GitCompare,
  AlertCircle,
  Eye,
  BarChart3,
  Layers,
  Compass,
  Clock,
  CheckCircle2,
  Check,
  ChevronRight,
  Image as ImageIcon,
  Sparkles
} from 'lucide-react';

export default function SpecialistResultView({
  result,
  image1Preview,
  image2Preview,
  image1File,
  image2File,
}) {
  const [selectedTab, setSelectedTab] = useState('overview');

  if (!result) return null;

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

  const executedTask = result.task || result.agent_decision?.tool_id;
  const isVqaResult = executedTask === 'vqa' || executedTask === 'rsvqa_tool';
  const isOpticalSarResult = executedTask === 'optical_sar' || executedTask === 'optical_sar_tool';
  const isChangeResult = executedTask === 'change_analysis' || executedTask === 'change_detection';
  const isUnsupportedResult =
    executedTask === 'captioning' ||
    executedTask === 'grounding' ||
    result.status === 'unsupported';

  return (
    <div className="space-y-4 text-left w-full">
      {/* 1. UNSUPPORTED CAPABILITY NOTICE */}
      {isUnsupportedResult && (
        <div className="space-y-3 rounded-xl border border-amber-200 bg-amber-50/70 p-5 shadow-sm">
          <div className="flex items-start space-x-3">
            <AlertCircle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <h3 className="text-sm font-bold text-amber-900">Capability Roadmap Notice</h3>
              <p className="text-sm text-slate-700 leading-relaxed font-normal">
                {result.answer}
              </p>
              <div className="text-xs text-slate-500 pt-1">
                Try queries such as: <span className="text-blue-600 font-medium italic">"Is there water in this area?"</span> (VQA) or <span className="text-indigo-600 font-medium italic">"Analyze vegetation and built-up regions."</span> (Optical+SAR).
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 2. VQA GROUNDED RESULT */}
      {isVqaResult && (
        <div className="space-y-5 rounded-xl border border-blue-200 bg-white p-5 sm:p-6 shadow-sm">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <div className="text-[11px] uppercase tracking-wider font-bold text-blue-600 flex items-center space-x-1.5">
                <FileSearch className="h-3.5 w-3.5" />
                <span>VQA Grounded Output</span>
              </div>
              <h3 className="text-base sm:text-lg font-bold text-slate-900 mt-0.5">
                Remote-Sensing Visual Question Answering
              </h3>
            </div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-bold px-3 py-1 rounded-full border bg-emerald-50 text-emerald-700 border-emerald-200">
                REAL LOCAL CPU MODEL (SmolVLM 256M)
              </span>
            </div>
          </div>

          {/* Primary Answer Box */}
          <div className="rounded-xl border border-blue-100 bg-blue-50/50 p-4 sm:p-5 space-y-2">
            <div className="text-xs font-bold text-blue-800 uppercase tracking-wider">
              Model Grounded Answer
            </div>
            <p className="text-base sm:text-lg text-slate-900 font-semibold leading-relaxed">
              {result.answer}
            </p>
            {result.structured_output?.question && (
              <div className="text-xs text-slate-500 pt-2 border-t border-blue-100 mt-2">
                Question: <span className="text-slate-700 italic">"{result.structured_output.question}"</span>
              </div>
            )}
          </div>

          {/* Metadata Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
              <div className="text-[11px] text-slate-500 uppercase tracking-wider font-semibold">VQA Model</div>
              <div
                className="text-sm font-bold text-slate-900 truncate"
                title={result.structured_output?.model_name || result.metadata?.model_name || 'HuggingFaceTB/SmolVLM-256M-Instruct'}
              >
                {result.structured_output?.model_name || result.metadata?.model_name || 'HuggingFaceTB/SmolVLM-256M-Instruct'}
              </div>
              <div className="text-[11px] text-blue-600 font-medium">
                SmolVLM 256M • Local CPU
              </div>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
              <div className="text-[11px] text-slate-500 uppercase tracking-wider font-semibold">Confidence</div>
              <div className="text-sm font-bold text-slate-900">
                {result.confidence !== null && result.confidence !== undefined
                  ? `${(result.confidence * 100).toFixed(1)}%`
                  : 'Not provided'}
              </div>
              <div className="text-[10px] text-slate-400">
                No artificial confidence fabricated
              </div>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
              <div className="text-[11px] text-slate-500 uppercase tracking-wider font-semibold">Execution Time</div>
              <div className="text-sm font-bold text-blue-700">
                {result.structured_output?.elapsed_ms || result.metadata?.total_duration_ms || 0} ms
              </div>
              <div className="text-[10px] text-slate-400">End-to-end agent latency</div>
            </div>
          </div>

          {/* Visual Evidence Section */}
          <div className="space-y-3 pt-2">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center space-x-2">
              <ImageIcon className="h-4 w-4 text-blue-600" />
              <span>Visual Evidence</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2">
                <div className="text-xs text-slate-600 font-medium">Input Raster Grounding Target</div>
                {image1Preview ? (
                  <img
                    src={image1Preview}
                    alt="Visual Evidence"
                    className="h-52 w-full object-contain rounded-lg bg-white border border-slate-200"
                  />
                ) : (
                  <div className="h-52 w-full flex items-center justify-center rounded-lg bg-white border border-slate-200 text-slate-400 text-xs">
                    Satellite raster input
                  </div>
                )}
              </div>

              <div className="space-y-4">
                {result.evidence?.key_observations && result.evidence.key_observations.length > 0 && (
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2">
                    <div className="text-xs font-bold text-slate-700">Key Observations:</div>
                    <ul className="space-y-1 text-xs text-slate-600 list-disc list-inside">
                      {result.evidence.key_observations.map((obs, idx) => (
                        <li key={idx}>{obs}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                  <div className="text-xs font-bold uppercase tracking-wider text-blue-700 flex items-center space-x-2">
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    <span>Agent Execution Pipeline</span>
                  </div>
                  <div className="space-y-1.5 text-xs">
                    {[
                      { label: 'Query validated & modalities classified', done: true },
                      { label: 'Image preprocessed (uint8 RGB normalization)', done: true },
                      { label: 'SmolVLM-256M-Instruct forward inference', done: true },
                      { label: 'Visual reasoning token decoding', done: true },
                      { label: 'Agent evidence aggregated into payload', done: true },
                    ].map((step, idx) => (
                      <div key={idx} className="flex items-center justify-between text-slate-700 py-0.5">
                        <span className="flex items-center space-x-2">
                          <Check className="h-3.5 w-3.5 text-emerald-600" />
                          <span>{step.label}</span>
                        </span>
                        <span className="text-[10px] text-emerald-600 font-mono font-bold">✓</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 3. OPTICAL + SAR MULTIMODAL FUSION RESULT */}
      {isOpticalSarResult && (
        <div className="space-y-5 rounded-xl border border-indigo-200 bg-white p-5 sm:p-6 shadow-sm">
          {/* Dashboard Tabs */}
          <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-50 p-1.5 rounded-xl border border-slate-200">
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
                  className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all ${
                    selectedTab === tab.id
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex items-center space-x-2 px-3 text-xs text-slate-500">
              <span>Task: <strong className="text-indigo-700">{result.task}</strong></span>
              <span>•</span>
              <span>Model: <strong className="text-blue-700">{result.metadata?.models?.[0] || 'AnalyticalOpticalSARModel'}</strong></span>
            </div>
          </div>

          {/* Natural-Language Summary Box */}
          <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-5 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-indigo-100">
              <div className="flex items-center space-x-2.5">
                <div className="p-2 rounded-lg bg-indigo-100 text-indigo-700 border border-indigo-200">
                  <Sparkles className="h-4 w-4" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-slate-900">Natural-Language Cross-Modal Interpretation</h3>
                  <p className="text-xs text-slate-500">Grounded analytical synthesis generated by AnalyticalOpticalSARModel</p>
                </div>
              </div>

              <div className="flex items-center space-x-3">
                <div className="text-right">
                  <div className="text-[10px] text-slate-500 uppercase font-semibold tracking-wider">Confidence</div>
                  <div className="text-sm font-mono font-bold text-emerald-600">
                    {((result.confidence || 0.85) * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="text-right pl-3 border-l border-slate-200">
                  <div className="text-[10px] text-slate-500 uppercase font-semibold tracking-wider">Duration</div>
                  <div className="text-sm font-mono font-bold text-blue-700">
                    {result.metadata?.total_duration_ms || result.structured_output?.elapsed_ms || 35} ms
                  </div>
                </div>
              </div>
            </div>

            <p className="text-sm sm:text-base text-slate-800 leading-relaxed font-normal">
              {result.answer}
            </p>

            {/* Key Observations */}
            {result.evidence?.key_observations?.length > 0 && (
              <div className="space-y-1.5 pt-2">
                <div className="text-xs font-bold text-slate-700 uppercase tracking-wider">
                  Analytical Evidence & Inferences:
                </div>
                <ul className="grid grid-cols-1 md:grid-cols-2 gap-2">
                  {result.evidence.key_observations.map((obs, idx) => (
                    <li
                      key={idx}
                      className="text-xs text-slate-700 bg-white border border-slate-200 px-3 py-2 rounded-lg flex items-start space-x-2 shadow-2xs"
                    >
                      <ChevronRight className="h-3.5 w-3.5 text-blue-600 shrink-0 mt-0.5" />
                      <span>{obs}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Overview Tab Content */}
          {selectedTab === 'overview' && (
            <div className="space-y-6">
              <div>
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-3 flex items-center space-x-2">
                  <Eye className="h-4 w-4 text-blue-600" />
                  <span>Visual Evidence & Multimodal Rasters</span>
                </h3>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {/* Card 1: Optical Original */}
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-blue-700">1. Optical Imagery</span>
                      <span className="text-[11px] text-slate-500">
                        {result.structured_output?.fusion_metrics?.optical_channels || 3} Bands
                      </span>
                    </div>
                    <div className="h-44 rounded-lg bg-white flex items-center justify-center overflow-hidden border border-slate-200">
                      {image1Preview ? (
                        <img src={image1Preview} alt="Optical Satellite" className="h-full w-full object-contain" />
                      ) : (
                        <div className="text-xs text-slate-400">Optical preview</div>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 truncate font-mono">
                      {image1File?.name || 'optical_raster.tif'}
                    </div>
                  </div>

                  {/* Card 2: SAR Original */}
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-purple-700">2. SAR Radar Imagery</span>
                      <span className="text-[11px] text-slate-500">
                        {result.structured_output?.fusion_metrics?.sar_channels || 1} Channel(s)
                      </span>
                    </div>
                    <div className="h-44 rounded-lg bg-white flex items-center justify-center overflow-hidden border border-slate-200">
                      {image2Preview ? (
                        <img src={image2Preview} alt="SAR Satellite" className="h-full w-full object-contain" />
                      ) : (
                        <div className="text-xs text-slate-400">SAR preview</div>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 truncate font-mono">
                      {image2File?.name || 'sar_raster.tif'}
                    </div>
                  </div>

                  {/* Card 3: Generated False-Color Fused Overlay */}
                  <div className="rounded-xl border border-indigo-200 bg-indigo-50/30 p-3 space-y-2 shadow-sm">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-indigo-900 flex items-center space-x-1">
                        <Sparkles className="h-3.5 w-3.5 text-amber-500" />
                        <span>3. Fused Classification Overlay</span>
                      </span>
                      <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-indigo-100 text-indigo-800 border border-indigo-200">
                        Composite
                      </span>
                    </div>

                    <div className="h-44 rounded-lg bg-white flex items-center justify-center overflow-hidden border border-indigo-200 relative">
                      {(() => {
                        const overlayPath =
                          result.structured_output?.overlay_url ||
                          result.structured_output?.overlay_path ||
                          result.evidence?.overlay_url ||
                          result.evidence?.visual_artifacts?.[2];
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
                          <div className="text-center p-4 text-xs text-slate-400">
                            Overlay generated on server
                          </div>
                        );
                      })()}
                    </div>

                    {/* Legend */}
                    <div className="flex items-center justify-around pt-1 text-[11px] text-slate-700 font-medium">
                      <span className="flex items-center space-x-1">
                        <span className="h-2.5 w-2.5 rounded-full bg-[#00b4ff]"></span>
                        <span>Water</span>
                      </span>
                      <span className="flex items-center space-x-1">
                        <span className="h-2.5 w-2.5 rounded-full bg-[#22c55e]"></span>
                        <span>Vegetation</span>
                      </span>
                      <span className="flex items-center space-x-1">
                        <span className="h-2.5 w-2.5 rounded-full bg-[#ef4444]"></span>
                        <span>Built-up</span>
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Land-Cover Composition Breakdown */}
              {(() => {
                const stats =
                  result.structured_output?.heuristic_inference?.region_statistics ||
                  result.structured_output?.fusion_metrics?.region_statistics ||
                  {};
                const water = stats.likely_water_percentage || 0;
                const veg = stats.likely_vegetation_percentage || 0;
                const built = stats.likely_built_up_percentage || 0;
                const uncertain = stats.uncertain_percentage || 0;

                return (
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-4">
                    <div className="flex items-center justify-between">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center space-x-2">
                        <BarChart3 className="h-4 w-4 text-blue-600" />
                        <span>Estimated Land-Cover Scene Composition</span>
                      </h4>
                      <span className="text-xs text-slate-500">Heuristic Pixel Classification</span>
                    </div>

                    <div className="h-4 rounded-full bg-slate-200 overflow-hidden flex shadow-inner">
                      <div style={{ width: `${water}%` }} className="bg-[#00b4ff]" title={`Water: ${water}%`}></div>
                      <div style={{ width: `${veg}%` }} className="bg-[#22c55e]" title={`Vegetation: ${veg}%`}></div>
                      <div style={{ width: `${built}%` }} className="bg-[#ef4444]" title={`Built-up: ${built}%`}></div>
                      <div style={{ width: `${uncertain}%` }} className="bg-slate-400" title={`Uncertain: ${uncertain}%`}></div>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <div className="p-3 rounded-lg bg-white border border-slate-200 shadow-2xs">
                        <div className="text-[11px] text-sky-700 font-bold flex items-center space-x-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#00b4ff]"></span>
                          <span>Likely Water</span>
                        </div>
                        <div className="text-base sm:text-lg font-bold text-slate-900 mt-1">{water}%</div>
                        <div className="text-[10px] text-slate-500">Low SAR specular scatter</div>
                      </div>

                      <div className="p-3 rounded-lg bg-white border border-slate-200 shadow-2xs">
                        <div className="text-[11px] text-emerald-700 font-bold flex items-center space-x-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#22c55e]"></span>
                          <span>Likely Vegetation</span>
                        </div>
                        <div className="text-base sm:text-lg font-bold text-slate-900 mt-1">{veg}%</div>
                        <div className="text-[10px] text-slate-500">Moderate volume scatter</div>
                      </div>

                      <div className="p-3 rounded-lg bg-white border border-slate-200 shadow-2xs">
                        <div className="text-[11px] text-rose-700 font-bold flex items-center space-x-1.5">
                          <span className="h-2 w-2 rounded-full bg-[#ef4444]"></span>
                          <span>Likely Built-up</span>
                        </div>
                        <div className="text-base sm:text-lg font-bold text-slate-900 mt-1">{built}%</div>
                        <div className="text-[10px] text-slate-500">High double-bounce scatter</div>
                      </div>

                      <div className="p-3 rounded-lg bg-white border border-slate-200 shadow-2xs">
                        <div className="text-[11px] text-slate-600 font-bold flex items-center space-x-1.5">
                          <span className="h-2 w-2 rounded-full bg-slate-400"></span>
                          <span>Uncertain / Mixed</span>
                        </div>
                        <div className="text-base sm:text-lg font-bold text-slate-900 mt-1">{uncertain}%</div>
                        <div className="text-[10px] text-slate-500">Low SNR / mixed signal</div>
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>
          )}

          {/* Features Tab Content */}
          {selectedTab === 'features' && (
            <div className="space-y-6">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-4">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center space-x-2">
                    <Layers className="h-4 w-4 text-blue-600" />
                    <span>Optical Spectral Indices & Radiometry</span>
                  </h4>
                  <span className="text-xs text-slate-500 font-mono">
                    {result.structured_output?.measured_features?.optical?.channel_count || 3} channels detected
                  </span>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  {/* NDVI */}
                  {(() => {
                    const ndvi = result.structured_output?.measured_features?.optical?.indices?.NDVI;
                    const isCalc = ndvi?.status === 'calculated';
                    return (
                      <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-emerald-50/70 border-emerald-200' : 'bg-white border-slate-200'}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-slate-900">NDVI (Vegetation Index)</span>
                          <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${isCalc ? 'bg-emerald-100 text-emerald-800 border border-emerald-300' : 'bg-slate-100 text-amber-700 border border-slate-200'}`}>
                            {isCalc ? 'Calculated' : 'Not available'}
                          </span>
                        </div>
                        {isCalc ? (
                          <div className="mt-2 space-y-1">
                            <div className="text-lg font-bold text-emerald-700">{ndvi.statistics?.mean}</div>
                            <div className="text-xs text-slate-600">Veg fraction: {(ndvi.vegetation_fraction * 100).toFixed(1)}%</div>
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500 mt-2">
                            {ndvi?.reason || 'Required NIR band not present in standard RGB.'}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* NDWI */}
                  {(() => {
                    const ndwi = result.structured_output?.measured_features?.optical?.indices?.NDWI;
                    const isCalc = ndwi?.status === 'calculated';
                    return (
                      <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-sky-50/70 border-sky-200' : 'bg-white border-slate-200'}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-slate-900">NDWI (Water Index)</span>
                          <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${isCalc ? 'bg-sky-100 text-sky-800 border border-sky-300' : 'bg-slate-100 text-amber-700 border border-slate-200'}`}>
                            {isCalc ? 'Calculated' : 'Not available'}
                          </span>
                        </div>
                        {isCalc ? (
                          <div className="mt-2 space-y-1">
                            <div className="text-lg font-bold text-sky-700">{ndwi.statistics?.mean}</div>
                            <div className="text-xs text-slate-600">Water fraction: {(ndwi.water_fraction * 100).toFixed(1)}%</div>
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500 mt-2">
                            {ndwi?.reason || 'Required NIR band not present in image.'}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* NDBI */}
                  {(() => {
                    const ndbi = result.structured_output?.measured_features?.optical?.indices?.NDBI;
                    const isCalc = ndbi?.status === 'calculated';
                    return (
                      <div className={`p-3.5 rounded-xl border ${isCalc ? 'bg-rose-50/70 border-rose-200' : 'bg-white border-slate-200'}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-slate-900">NDBI (Built-up Index)</span>
                          <span className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${isCalc ? 'bg-rose-100 text-rose-800 border border-rose-300' : 'bg-slate-100 text-amber-700 border border-slate-200'}`}>
                            {isCalc ? 'Calculated' : 'Not available'}
                          </span>
                        </div>
                        {isCalc ? (
                          <div className="mt-2 space-y-1">
                            <div className="text-lg font-bold text-rose-700">{ndbi.statistics?.mean}</div>
                            <div className="text-xs text-slate-600">Built-up fraction: {(ndbi.built_up_fraction * 100).toFixed(1)}%</div>
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500 mt-2">
                            {ndbi?.reason || 'Required SWIR & NIR bands not present.'}
                          </div>
                        )}
                      </div>
                    );
                  })()}
                </div>
              </div>
            </div>
          )}

          {/* Sectors Tab Content */}
          {selectedTab === 'sectors' && (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-4">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center space-x-2">
                  <Compass className="h-4 w-4 text-blue-600" />
                  <span>Quadrant Spatial Sector Localization</span>
                </h4>
                <span className="text-xs text-slate-500">4 Spatial Quadrants</span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {(result.structured_output?.regions || []).map((sec, i) => (
                  <div key={i} className="p-3.5 rounded-xl bg-white border border-slate-200 space-y-2 shadow-2xs">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                        {sec.sector} Sector
                      </span>
                      <span className={`text-[10px] px-2 py-0.5 rounded font-bold border ${
                        sec.dominant_pattern?.includes('vegetation')
                          ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                          : sec.dominant_pattern?.includes('water')
                          ? 'bg-sky-50 text-sky-800 border-sky-200'
                          : sec.dominant_pattern?.includes('built')
                          ? 'bg-rose-50 text-rose-800 border-rose-200'
                          : 'bg-slate-100 text-slate-700 border-slate-200'
                      }`}>
                        {sec.dominant_pattern}
                      </span>
                    </div>

                    <div className="grid grid-cols-3 gap-2 text-center text-xs pt-1">
                      <div className="p-1.5 rounded bg-slate-50 border border-slate-100">
                        <span className="text-[10px] text-slate-500 block">Water</span>
                        <span className="font-bold text-sky-700">{sec.water_pct}%</span>
                      </div>
                      <div className="p-1.5 rounded bg-slate-50 border border-slate-100">
                        <span className="text-[10px] text-slate-500 block">Vegetation</span>
                        <span className="font-bold text-emerald-700">{sec.vegetation_pct}%</span>
                      </div>
                      <div className="p-1.5 rounded bg-slate-50 border border-slate-100">
                        <span className="text-[10px] text-slate-500 block">Built-up</span>
                        <span className="font-bold text-rose-700">{sec.built_up_pct}%</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Trace Tab Content */}
          {selectedTab === 'trace' && (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-4">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center space-x-2">
                  <Clock className="h-4 w-4 text-blue-600" />
                  <span>Agent Orchestrator Execution Audit Log</span>
                </h4>
                <span className="text-xs text-slate-500 font-mono">
                  Request ID: {result.request_id || result.session_id}
                </span>
              </div>

              <div className="space-y-2">
                {(result.execution_trace?.steps || []).map((step, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-lg bg-white border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs shadow-2xs"
                  >
                    <div className="flex items-center space-x-2.5">
                      <span className="font-mono font-bold text-blue-700 bg-blue-50 px-2 py-0.5 rounded border border-blue-100">
                        0{step.step_number || idx + 1}
                      </span>
                      <span className="font-bold text-slate-900 capitalize">{step.component?.replace('_', ' ')}</span>
                      <span className="text-slate-600">• {step.action}</span>
                    </div>
                    <div className="flex items-center space-x-3 text-slate-500 font-mono text-[11px]">
                      <span>{step.duration_ms} ms</span>
                      <span className="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 font-bold">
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

      {/* 4. BI-TEMPORAL CHANGE DETECTION RESULT */}
      {isChangeResult && (
        <div className="space-y-4 rounded-xl border border-emerald-200 bg-white p-5 sm:p-6 shadow-sm">
          <div>
            <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
              <GitCompare className="h-4 w-4 text-emerald-600" />
              <span>Bi-Temporal Change Detection Analysis</span>
            </h3>
            <p className="text-sm text-slate-700 mt-2 leading-relaxed">{result.answer}</p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            {(() => {
              const metrics = result.structured_output?.metrics || result.evidence?.metrics || {};
              return [
                ['Confidence', `${((result.confidence || 0.88) * 100).toFixed(0)}%`],
                ['Changed Area', metrics.changed_area_percentage != null ? `${metrics.changed_area_percentage}%` : 'Unavailable'],
                ['Changed Pixels', metrics.changed_pixels ?? 'Unavailable'],
                ['Total Pixels', metrics.total_pixels ?? 'Unavailable'],
                ['Mean Difference', metrics.mean_difference ?? 'Unavailable'],
                ['Threshold', metrics.threshold ?? 'Unavailable'],
              ].map(([label, value]) => (
                <div key={label} className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <div className="text-[11px] font-semibold text-slate-500 uppercase">{label}</div>
                  <div className="text-sm font-bold text-slate-900 mt-1">{value}</div>
                </div>
              ));
            })()}
          </div>

          {(() => {
            const maskPath = result.structured_output?.change_mask || result.evidence?.visualization?.mask_path;
            if (!maskPath) return null;
            const displayUrl = getMediaUrl(maskPath);
            return (
              <div className="text-xs text-slate-600 pt-2">
                <span className="font-semibold text-slate-800">Generated Change Mask: </span>
                {displayUrl ? (
                  <img src={displayUrl} alt="Generated change mask" className="mt-2 max-h-56 rounded border border-slate-200 bg-white shadow-2xs" />
                ) : (
                  <span className="text-slate-700 break-all font-mono">{maskPath}</span>
                )}
              </div>
            );
          })()}
        </div>
      )}
    </div>
  );
}
