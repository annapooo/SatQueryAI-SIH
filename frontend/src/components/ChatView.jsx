import React, { useRef, useEffect } from 'react';
import {
  Bot,
  User,
  Send,
  Sparkles,
  Upload,
  Image as ImageIcon,
  X,
  Plus,
  RefreshCw,
  Trash2,
  Activity,
  AlertCircle,
  HelpCircle,
} from 'lucide-react';
import AgentDecisionCard from './AgentDecisionCard';
import SpecialistResultView from './SpecialistResultView';

const SUGGESTED_QUESTIONS = [
  { text: 'Is there water present in this area?', tag: 'VQA • 1 Image' },
  { text: 'What type of land cover is visible in this image?', tag: 'VQA • 1 Image' },
  { text: 'Analyze vegetation, water and built-up regions using both images.', tag: 'Optical+SAR • 2 Images' },
  { text: 'What changed between these images?', tag: 'Change Detection • 2 Images' },
  { text: 'Which areas changed the most?', tag: 'Follow-up • 2 Images' },
  { text: 'Describe this satellite scene.', tag: 'Roadmap Notice' }
];

export default function ChatView({
  messages,
  query,
  setQuery,
  analysisLoading,
  onSendMessage,
  onRetryMessage,
  onNewAnalysis,
  onClearChat,
  image1File,
  image2File,
  image1Preview,
  image2Preview,
  setImage1File,
  setImage2File,
}) {
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, analysisLoading]);

  const handleImageUpload = (setter) => (e) => {
    const file = e.target.files?.[0] || null;
    setter(file);
  };

  const hasAnyImages = Boolean(image1File || image2File);
  const imageCount = (image1File ? 1 : 0) + (image2File ? 1 : 0);

  return (
    <div className="flex flex-col h-[calc(100vh-140px)] min-h-[600px] max-w-5xl mx-auto w-full rounded-2xl bg-white border border-slate-200 shadow-sm overflow-hidden text-left">
      {/* Chat Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-200 bg-slate-50/90 backdrop-blur-sm z-10">
        <div className="flex items-center space-x-3">
          <div className="h-8 w-8 rounded-lg bg-blue-600 flex items-center justify-center shadow-sm text-white">
            <Bot className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-sm font-bold text-slate-900">SatQuery Conversational Assistant</span>
              <span className="text-[10px] uppercase font-mono font-semibold px-2 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200">
                Auto Agent Active
              </span>
            </div>
            <p className="text-xs text-slate-500">
              {hasAnyImages
                ? `Images Loaded (${imageCount}): Available across all conversation turns`
                : 'Upload satellite image(s) to start conversational analysis'}
            </p>
          </div>
        </div>

        {/* Global Chat Action Buttons */}
        <div className="flex items-center space-x-2">
          <button
            type="button"
            onClick={onClearChat}
            disabled={messages.length === 0}
            title="Clear chat messages while keeping uploaded imagery"
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-all shadow-2xs"
          >
            <Trash2 className="h-3.5 w-3.5 text-slate-500" />
            <span>Clear Chat</span>
          </button>

          <button
            type="button"
            onClick={onNewAnalysis}
            title="Reset everything: clear images, conversation, and results"
            className="flex items-center space-x-1.5 px-3.5 py-1.5 rounded-lg text-xs font-bold bg-blue-600 hover:bg-blue-700 text-white transition-all shadow-sm"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>New Analysis</span>
          </button>
        </div>
      </div>

      {/* Image Stage Dock / Active Imagery Header */}
      <div className="px-5 py-2.5 bg-slate-100/70 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex items-center space-x-2 text-slate-700">
          <span className="font-bold text-xs uppercase tracking-wider text-slate-800 flex items-center space-x-1.5">
            <ImageIcon className="h-3.5 w-3.5 text-blue-600" />
            <span>Active Imagery Stage:</span>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Image 1 Pill */}
          {image1File ? (
            <div className="flex items-center space-x-2 bg-white border border-blue-300 px-2.5 py-1 rounded-lg shadow-2xs">
              {image1Preview && (
                <img src={image1Preview} alt="Img 1" className="h-5 w-5 rounded object-cover border border-slate-200" />
              )}
              <span className="font-bold text-blue-800 truncate max-w-[140px]" title={image1File.name}>
                1. {image1File.name} (T1 / Optical)
              </span>
              <label className="cursor-pointer text-slate-400 hover:text-blue-600" title="Replace Image 1">
                <RefreshCw className="h-3 w-3" />
                <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage1File)} className="sr-only" />
              </label>
              <button
                type="button"
                onClick={() => setImage1File(null)}
                className="text-slate-400 hover:text-rose-600"
                title="Remove Image 1"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ) : (
            <label className="cursor-pointer flex items-center space-x-1.5 bg-white hover:bg-blue-50/50 border border-dashed border-blue-400 px-3 py-1 rounded-lg text-blue-700 font-medium transition-all shadow-2xs">
              <Upload className="h-3.5 w-3.5 text-blue-600" />
              <span>+ Upload Image 1 (Optical / T1 / VQA)</span>
              <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage1File)} className="sr-only" />
            </label>
          )}

          {/* Image 2 Pill */}
          {image2File ? (
            <div className="flex items-center space-x-2 bg-white border border-purple-300 px-2.5 py-1 rounded-lg shadow-2xs">
              {image2Preview && (
                <img src={image2Preview} alt="Img 2" className="h-5 w-5 rounded object-cover border border-slate-200" />
              )}
              <span className="font-bold text-purple-800 truncate max-w-[140px]" title={image2File.name}>
                2. {image2File.name} (T2 / SAR)
              </span>
              <label className="cursor-pointer text-slate-400 hover:text-purple-600" title="Replace Image 2">
                <RefreshCw className="h-3 w-3" />
                <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage2File)} className="sr-only" />
              </label>
              <button
                type="button"
                onClick={() => setImage2File(null)}
                className="text-slate-400 hover:text-rose-600"
                title="Remove Image 2"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ) : (
            <label className="cursor-pointer flex items-center space-x-1.5 bg-white hover:bg-purple-50/50 border border-dashed border-purple-400 px-3 py-1 rounded-lg text-purple-700 font-medium transition-all shadow-2xs">
              <Upload className="h-3.5 w-3.5 text-purple-600" />
              <span>+ Upload Image 2 (SAR / T2 Optional)</span>
              <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage2File)} className="sr-only" />
            </label>
          )}
        </div>
      </div>

      {/* Chat Messages Scrolling Area */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6 bg-[#F7F9FC]">
        {/* Welcome / Empty State */}
        {messages.length === 0 && (
          <div className="max-w-2xl mx-auto my-8 p-6 sm:p-8 rounded-2xl bg-white border border-slate-200 text-center space-y-5 shadow-sm">
            <div className="h-14 w-14 mx-auto rounded-2xl bg-blue-50 border border-blue-200 flex items-center justify-center text-blue-600 shadow-sm">
              <Sparkles className="h-7 w-7" />
            </div>

            <div className="space-y-2">
              <h2 className="text-xl font-bold text-slate-900">
                Conversational Satellite Intelligence
              </h2>
              <p className="text-sm text-slate-600 max-w-lg mx-auto leading-relaxed">
                Upload your satellite rasters once and query freely. SatQuery’s autonomous Agent Controller inspects questions and dynamically routes each query to real vision-language models or analytical specialists.
              </p>
            </div>

            {/* Quick Upload Action if no images */}
            {!hasAnyImages && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 max-w-md mx-auto">
                <label className="cursor-pointer p-4 rounded-xl border-2 border-dashed border-blue-300 bg-blue-50/40 hover:bg-blue-50 text-center space-y-1.5 transition-all">
                  <Upload className="h-5 w-5 text-blue-600 mx-auto" />
                  <span className="text-xs font-bold text-blue-900 block">Upload Image 1</span>
                  <span className="text-[11px] text-slate-500 block">Optical / T1 / Single VQA</span>
                  <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage1File)} className="sr-only" />
                </label>

                <label className="cursor-pointer p-4 rounded-xl border-2 border-dashed border-purple-300 bg-purple-50/40 hover:bg-purple-50 text-center space-y-1.5 transition-all">
                  <Upload className="h-5 w-5 text-purple-600 mx-auto" />
                  <span className="text-xs font-bold text-purple-900 block">Upload Image 2</span>
                  <span className="text-[11px] text-slate-500 block">SAR Radar / T2 Pair</span>
                  <input type="file" accept="image/*,.tif,.tiff" onChange={handleImageUpload(setImage2File)} className="sr-only" />
                </label>
              </div>
            )}

            {/* Suggested Starter Prompts */}
            <div className="space-y-2.5 pt-2 text-left">
              <div className="text-xs font-bold text-slate-700 flex items-center space-x-1.5">
                <HelpCircle className="h-3.5 w-3.5 text-blue-600" />
                <span>Try these natural-language queries:</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {SUGGESTED_QUESTIONS.slice(0, 4).map((q, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setQuery(q.text)}
                    className="p-3 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-white hover:border-blue-300 text-left text-xs text-slate-800 transition-all flex items-start justify-between space-x-2 shadow-2xs"
                  >
                    <span className="font-medium">{q.text}</span>
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-white text-slate-600 shrink-0 border border-slate-200">
                      {q.tag}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Message Stream */}
        {messages.map((msg) => {
          const isUser = msg.sender === 'user';

          return (
            <div
              key={msg.id}
              className={`flex gap-3.5 ${isUser ? 'justify-end' : 'justify-start'}`}
            >
              {/* Agent Avatar */}
              {!isUser && (
                <div className="h-9 w-9 rounded-xl bg-blue-600 flex items-center justify-center shrink-0 shadow-sm text-white mt-1">
                  <Bot className="h-5 w-5" />
                </div>
              )}

              {/* Message Content Bubble */}
              <div
                className={`max-w-3xl space-y-3 ${
                  isUser
                    ? 'bg-blue-50 border border-blue-200 text-slate-900 px-5 py-3.5 rounded-2xl rounded-tr-none shadow-2xs'
                    : 'w-full bg-white border border-slate-200 p-4 sm:p-5 rounded-2xl rounded-tl-none shadow-sm'
                }`}
              >
                {/* User Message */}
                {isUser && (
                  <div className="space-y-2">
                    <p className="text-sm sm:text-base font-semibold leading-relaxed text-slate-900">{msg.text}</p>
                    {msg.imageCount > 0 && (
                      <div className="flex items-center space-x-1.5 pt-1 text-xs text-blue-700 font-medium border-t border-blue-100">
                        <ImageIcon className="h-3.5 w-3.5" />
                        <span>Analyzed with {msg.imageCount} attached satellite image(s)</span>
                      </div>
                    )}
                  </div>
                )}

                {/* Agent Response */}
                {!isUser && (
                  <div className="space-y-4">
                    {/* Error State */}
                    {msg.error ? (
                      <div className="space-y-3 p-4 rounded-xl border border-rose-200 bg-rose-50 text-xs text-rose-800">
                        <div className="flex items-start space-x-2">
                          <AlertCircle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
                          <div className="space-y-1">
                            <div className="font-bold">Analysis could not be completed</div>
                            <div>{msg.error}</div>
                          </div>
                        </div>
                        {msg.originalQuery && (
                          <button
                            type="button"
                            onClick={() => onRetryMessage(msg.originalQuery)}
                            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-rose-100 hover:bg-rose-200 border border-rose-300 text-rose-800 font-semibold transition-all"
                          >
                            <RefreshCw className="h-3 w-3" />
                            <span>Retry Analysis</span>
                          </button>
                        )}
                      </div>
                    ) : (
                      <>
                        {/* 1. Transparent Agent Decision Card */}
                        {msg.result?.agent_decision && (
                          <AgentDecisionCard decision={msg.result.agent_decision} />
                        )}

                        {/* 2. Specialist Result Card */}
                        {msg.result && (
                          <SpecialistResultView
                            result={msg.result}
                            image1Preview={msg.image1Preview || image1Preview}
                            image2Preview={msg.image2Preview || image2Preview}
                            image1File={image1File}
                            image2File={image2File}
                          />
                        )}
                      </>
                    )}
                  </div>
                )}

                {/* Timestamp */}
                <div
                  className={`text-[10px] font-mono ${
                    isUser ? 'text-slate-500 text-right' : 'text-slate-400 text-left'
                  }`}
                >
                  {msg.timestamp}
                </div>
              </div>

              {/* User Avatar */}
              {isUser && (
                <div className="h-9 w-9 rounded-xl bg-slate-200 border border-slate-300 flex items-center justify-center shrink-0 shadow-2xs mt-1 text-slate-700">
                  <User className="h-5 w-5" />
                </div>
              )}
            </div>
          );
        })}

        {/* Loading Indicator */}
        {analysisLoading && (
          <div className="flex gap-3.5 justify-start items-start">
            <div className="h-9 w-9 rounded-xl bg-blue-600 flex items-center justify-center shrink-0 shadow-sm text-white animate-pulse">
              <Bot className="h-5 w-5" />
            </div>

            <div className="bg-white border border-blue-200 p-5 rounded-2xl rounded-tl-none shadow-sm space-y-3 max-w-md">
              <div className="flex items-center space-x-3 text-blue-700">
                <Activity className="h-5 w-5 animate-spin" />
                <span className="text-sm font-bold">Agent is analyzing satellite imagery...</span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Autonomous Controller is validating raster dimensions, classifying query semantics, and running specialist ML model inference.
              </p>
              <div className="flex space-x-1.5 pt-1">
                <span className="h-2 w-2 rounded-full bg-blue-600 animate-bounce"></span>
                <span className="h-2 w-2 rounded-full bg-indigo-600 animate-bounce delay-150"></span>
                <span className="h-2 w-2 rounded-full bg-sky-600 animate-bounce delay-300"></span>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Suggested Query Chips (when chat is active) */}
      {messages.length > 0 && (
        <div className="px-5 py-2 bg-slate-50 border-t border-slate-200 flex items-center space-x-2 overflow-x-auto no-scrollbar">
          <span className="text-[10px] uppercase font-bold text-slate-500 shrink-0">Quick Queries:</span>
          {SUGGESTED_QUESTIONS.map((q, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setQuery(q.text)}
              className="text-xs px-3 py-1 rounded-full bg-white border border-slate-300 hover:border-blue-400 hover:text-blue-700 text-slate-700 shrink-0 transition-all truncate max-w-[240px] shadow-2xs font-medium"
            >
              {q.text}
            </button>
          ))}
        </div>
      )}

      {/* Persistent Bottom Chat Input Bar */}
      <div className="p-4 bg-white border-t border-slate-200">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (query.trim() && !analysisLoading) {
              onSendMessage(query);
            }
          }}
          className="flex flex-col sm:flex-row items-center gap-3"
        >
          <div className="relative flex-1 w-full">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                hasAnyImages
                  ? 'Ask another question about these images (e.g. Is there water? What changed?)...'
                  : 'Upload an image above and type your question...'
              }
              disabled={analysisLoading}
              className="w-full bg-white border border-slate-300 rounded-xl px-4 py-3 text-sm text-slate-900 placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all pr-10 shadow-2xs"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery('')}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 text-xs"
              >
                ✕
              </button>
            )}
          </div>

          <button
            type="submit"
            disabled={!query.trim() || analysisLoading || !hasAnyImages}
            title={!hasAnyImages ? 'Please upload at least 1 image' : 'Send query to Agent Controller'}
            className="w-full sm:w-auto px-7 py-3 rounded-xl font-bold text-sm bg-blue-600 hover:bg-blue-700 text-white shadow-sm disabled:opacity-40 disabled:cursor-not-allowed transition-all flex items-center justify-center space-x-2 shrink-0"
          >
            {analysisLoading ? (
              <>
                <Activity className="h-4 w-4 animate-spin" />
                <span>Analyzing...</span>
              </>
            ) : (
              <>
                <span>Analyze</span>
                <Send className="h-4 w-4" />
              </>
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
