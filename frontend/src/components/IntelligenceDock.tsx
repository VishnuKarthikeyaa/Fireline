import React, { useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Plus,
  Route,
  Send,
} from 'lucide-react';

export interface RagCitation {
  source: string;
  excerpt: string;
  score: number;
}

export interface RagReasonResponse {
  unit_id?: string;
  recommended_pathway: [number, number][];
  resource_allocation: string;
  reasoning: string;
  citations: RagCitation[];
  confidence: number;
  engine?: 'adaption_ai' | 'offline_fallback' | string;
}

export interface IntelligenceDockProps {
  apiBase: string;
  backendOnline: boolean;
  selectedUnitId: string | null;
  onPathwayRecommended?: (pathway: [number, number][]) => void;
  onNotify?: (msg: string) => void;
}

export const IntelligenceDock: React.FC<IntelligenceDockProps> = ({
  apiBase,
  backendOnline,
  selectedUnitId,
  onPathwayRecommended,
  onNotify,
}) => {
  const [query, setQuery] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<RagReasonResponse | null>(null);
  const [expandedCitation, setExpandedCitation] = useState<number | null>(null);

  const [kbOpen, setKbOpen] = useState<boolean>(false);
  const [kbTitle, setKbTitle] = useState<string>('');
  const [kbContent, setKbContent] = useState<string>('');
  const [ingesting, setIngesting] = useState<boolean>(false);

  const handleReason = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = query.trim() || 'Recommend safe pathway and resource calibration';
    setLoading(true);
    try {
      if (backendOnline) {
        const res = await fetch(`${apiBase}/api/rag/reason`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q, unit_id: selectedUnitId }),
        });
        if (res.ok) {
          const data = (await res.json()) as RagReasonResponse;
          setResult(data);
          onPathwayRecommended?.(data.recommended_pathway ?? []);
          return;
        }
      }
      const fallback: RagReasonResponse = {
        unit_id: selectedUnitId ?? 'U1',
        recommended_pathway: [
          [8, 10],
          [16, 18],
          [24, 24],
          [31, 31],
        ],
        resource_allocation:
          'OFFLINE RAG FALLBACK: Route aerials to head fire; hold tankers on <=25° flanks.',
        reasoning:
          'Local heuristic fallback active while FastAPI backend is offline.',
        citations: [
          {
            source: 'nilgiri_slope_safety.md',
            excerpt:
              'Prefer lateral flank approaches or ridgeline anchor points with slope <= 25 deg.',
            score: 0.72,
          },
        ],
        confidence: 0.75,
        engine: 'offline_fallback',
      };
      setResult(fallback);
      onPathwayRecommended?.(fallback.recommended_pathway);
    } finally {
      setLoading(false);
    }
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!kbTitle.trim() || !kbContent.trim()) return;
    setIngesting(true);
    try {
      if (!backendOnline) {
        onNotify?.('Backend offline — start FastAPI :8000 to persist SOPs');
        return;
      }
      const res = await fetch(`${apiBase}/api/rag/ingest`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: kbTitle.trim(), content: kbContent.trim() }),
      });
      if (res.ok) {
        const data = await res.json();
        onNotify?.(`Indexed ${data.filename} (${data.total_chunks} chunks)`);
        setKbTitle('');
        setKbContent('');
        setKbOpen(false);
      } else {
        onNotify?.('Failed to ingest SOP document');
      }
    } finally {
      setIngesting(false);
    }
  };

  const activeEngine = result?.engine === 'adaption_ai' ? 'adaption_ai' : 'offline_fallback';

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-3 shadow-sm flex flex-col gap-2.5 shrink-0">
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <BookOpen className="w-3.5 h-3.5 text-[#16A34A] shrink-0" strokeWidth={1.75} />
            <span className="whitespace-nowrap font-semibold text-xs tracking-wider text-slate-800 uppercase">
              COPILOT
            </span>
          </div>
          <button
            type="button"
            onClick={() => setKbOpen((o) => !o)}
            className="text-[11px] font-medium px-2.5 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 flex items-center gap-1 transition-colors shrink-0 whitespace-nowrap"
          >
            <Plus className="w-3 h-3 text-[#16A34A]" strokeWidth={1.75} />
            Update KB
          </button>
        </div>
        <div className="flex items-center justify-between">
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap ${
              activeEngine === 'adaption_ai'
                ? 'bg-emerald-50 text-emerald-700'
                : 'bg-amber-50 text-amber-700'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                activeEngine === 'adaption_ai' ? 'bg-[#16A34A]' : 'bg-[#D97706]'
              }`}
            />
            {activeEngine === 'adaption_ai' ? 'Adaption AI' : 'Offline Fallback'}
          </span>
        </div>
      </div>

      {kbOpen && (
        <form
          onSubmit={handleIngest}
          className="bg-slate-50 border border-slate-200 rounded-xl p-2.5 flex flex-col gap-2"
        >
          <input
            type="text"
            value={kbTitle}
            onChange={(e) => setKbTitle(e.target.value)}
            placeholder="SOP Title (e.g. night_ops_rule)"
            className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500/30 focus:border-[#16A34A]"
          />
          <textarea
            rows={3}
            value={kbContent}
            onChange={(e) => setKbContent(e.target.value)}
            placeholder="Paste tactical rule or resource constraint..."
            className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500/30 focus:border-[#16A34A] resize-none"
          />
          <div className="flex justify-end gap-1.5">
            <button
              type="button"
              onClick={() => setKbOpen(false)}
              className="px-3 py-1 rounded-full bg-white border border-slate-200 text-[11px] font-medium text-slate-700 hover:bg-slate-50 transition-colors"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={ingesting}
              className="px-3 py-1 rounded-full bg-[#111827] hover:bg-slate-800 text-white text-[11px] font-medium disabled:opacity-50 transition-colors"
            >
              {ingesting ? 'Indexing...' : 'Save & Index'}
            </button>
          </div>
        </form>
      )}

      <form onSubmit={handleReason} className="flex gap-1.5">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Query telemetry & SOPs..."
          className="flex-1 min-w-0 bg-slate-50 border border-slate-200 rounded-full px-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-slate-400"
        />
        <button
          type="submit"
          disabled={loading}
          className="px-3 py-1.5 rounded-full bg-[#111827] hover:bg-slate-800 text-white disabled:opacity-50 transition-colors shrink-0"
          title="Run RAG Reasoning"
        >
          <Send className="w-3.5 h-3.5" strokeWidth={1.75} />
        </button>
      </form>

      {result && (
        <div className="bg-slate-50 border border-slate-200 rounded-xl p-2.5 flex flex-col gap-1.5 text-xs">
          <div className="flex items-center justify-between border-b border-slate-200 pb-1.5">
            <span className="text-[#16A34A] font-semibold flex items-center gap-1 tabular-nums">
              <Route className="w-3.5 h-3.5" strokeWidth={1.75} />
              {result.unit_id ?? 'FLEET'} • {result.recommended_pathway.length} pts
            </span>
            <span className="px-2 py-0.5 rounded-full bg-amber-50 text-amber-700 text-[10px] font-medium tabular-nums">
              {Math.round(result.confidence * 100)}% conf
            </span>
          </div>

          <div className="text-slate-900 font-medium leading-snug text-[11px]">
            {result.resource_allocation}
          </div>
          <div className="text-slate-600 text-[11px] leading-snug">
            {result.reasoning}
          </div>

          {result.citations.length > 0 && (
            <div className="flex flex-col gap-1 pt-1.5 border-t border-slate-200">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-medium">
                SOP Citations
              </div>
              {result.citations.map((c, idx) => {
                const isOpen = expandedCitation === idx;
                return (
                  <div
                    key={`${c.source}-${idx}`}
                    className="bg-white border border-slate-200 rounded-lg px-2.5 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => setExpandedCitation(isOpen ? null : idx)}
                      className="w-full flex items-center justify-between text-left"
                    >
                      <span className="text-slate-900 font-medium truncate pr-2 text-[11px]">
                        {c.source}
                      </span>
                      <span className="flex items-center gap-1 text-[10px] text-slate-500 tabular-nums shrink-0">
                        {(c.score * 100).toFixed(0)}%
                        {isOpen ? (
                          <ChevronUp className="w-3 h-3" strokeWidth={1.75} />
                        ) : (
                          <ChevronDown className="w-3 h-3" strokeWidth={1.75} />
                        )}
                      </span>
                    </button>
                    {isOpen && (
                      <div className="mt-1 text-[11px] text-slate-600 leading-relaxed border-t border-slate-100 pt-1">
                        {c.excerpt}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default IntelligenceDock;
