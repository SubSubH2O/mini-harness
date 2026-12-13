import { Terminal, Clock, Cpu } from "lucide-react";
import type { StepLog } from "../types";

export function StepTimeline({ steps }: { steps: StepLog[] }) {
  if (steps.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-center text-xs text-zinc-500">
        No steps yet.
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
      {steps.map((s, idx) => (
        <div
          key={`${s.step}-${idx}`}
          className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3 text-xs space-y-2"
        >
          <div className="flex items-center justify-between text-[11px] text-zinc-400">
            <span className="font-semibold text-zinc-200">Step {s.step}</span>
            <div className="flex items-center gap-2.5">
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3 w-3" />
                {s.latency_ms.toFixed(0)} ms
              </span>
              {s.usage && (
                <span className="inline-flex items-center gap-1 text-blue-400">
                  <Cpu className="h-3 w-3" />
                  {s.usage.total_tokens} tok
                </span>
              )}
            </div>
          </div>

          <div className="text-zinc-300 leading-relaxed">{s.thought}</div>

          {s.decision_type === "tool_call" && (
            <div className="space-y-1.5 pt-1 border-t border-zinc-800/80">
              <div className="flex items-center gap-1.5 font-mono text-[11px] text-emerald-400 break-all">
                <Terminal className="h-3 w-3 shrink-0" />
                <span>
                  {s.tool_name}({JSON.stringify(s.tool_args ?? {})})
                </span>
              </div>
              {s.error ? (
                <div className="rounded bg-red-950/40 border border-red-500/30 p-2 text-[11px] text-red-300">
                  {s.error}
                </div>
              ) : (
                s.observation && (
                  <pre className="max-h-28 overflow-auto rounded bg-zinc-900 p-2 font-mono text-[11px] text-zinc-400">
                    {s.observation.slice(0, 600)}
                  </pre>
                )
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
