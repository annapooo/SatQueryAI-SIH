import React from 'react';
import { Sparkles, Info } from 'lucide-react';

export default function AgentDecisionCard({ decision }) {
  if (!decision) return null;

  return (
    <div className="rounded-xl border border-blue-200 bg-white p-4 sm:p-5 space-y-4 shadow-sm text-left">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div className="flex items-center space-x-2.5">
          <div className="p-2 rounded-lg bg-blue-50 text-blue-600 border border-blue-100 shadow-sm">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
              <span>Agent Decision & Autonomous Orchestration</span>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200 font-mono font-semibold">
                Agent-First
              </span>
            </h3>
            <p className="text-xs text-slate-500">
              Query semantics, image count, and modalities dynamically routed by Agent Controller
            </p>
          </div>
        </div>
        <div className="flex items-center space-x-3 sm:text-right">
          <div>
            <span className="text-[10px] text-slate-500 uppercase font-semibold tracking-wider block">Decision Confidence</span>
            <span className="text-sm font-mono font-bold text-emerald-600">
              {((decision.confidence || 0.95) * 100).toFixed(0)}%
            </span>
          </div>
        </div>
      </div>

      {/* Tree-Structure Agent Decision Breakdown */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
          <span className="text-[10px] text-slate-500 uppercase font-semibold block">├─ Detected Intent</span>
          <span className="text-xs font-bold text-blue-700 block">{decision.detected_intent}</span>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
          <span className="text-[10px] text-slate-500 uppercase font-semibold block">├─ Input Modalities</span>
          <span className="text-xs font-bold text-indigo-700 block">{decision.inputs}</span>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
          <span className="text-[10px] text-slate-500 uppercase font-semibold block">├─ Selected Tool</span>
          <span className="text-xs font-bold text-emerald-700 block">{decision.selected_tool}</span>
        </div>
        <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-1">
          <span className="text-[10px] text-slate-500 uppercase font-semibold block">└─ Model / Engine</span>
          <span className="text-xs font-bold text-slate-900 truncate block" title={decision.model}>
            {decision.model}
          </span>
        </div>
      </div>

      {/* Routing Rationale Note */}
      {decision.reason && (
        <div className="p-3 rounded-lg bg-blue-50/60 border border-blue-100 flex items-start space-x-2 text-xs text-slate-700">
          <Info className="h-4 w-4 text-blue-600 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-slate-900">Routing Rationale: </span>
            <span>{decision.reason}</span>
          </div>
        </div>
      )}
    </div>
  );
}
