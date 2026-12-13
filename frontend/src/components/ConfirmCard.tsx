import { ShieldAlert, Check, X } from "lucide-react";
import type { PendingConfirm } from "../types";

interface Props {
  pending: PendingConfirm;
  onResolve: (allow: boolean) => void;
  submitting: boolean;
}

export function ConfirmCard({ pending, onResolve, submitting }: Props) {
  const { tool_name, arguments: args } = pending;

  return (
    <div
      role="alertdialog"
      aria-label={`Approval required for ${tool_name}`}
      className="self-start w-full max-w-2xl rounded-xl border border-amber-500/40 bg-amber-950/20 p-4 shadow-lg"
    >
      <div className="flex items-center gap-2 text-sm mb-2.5">
        <ShieldAlert className="h-4 w-4 text-amber-400 shrink-0" />
        <span className="font-semibold text-zinc-100">{tool_name}</span>
        {typeof args.path === "string" && (
          <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-xs text-zinc-300 font-mono">
            {args.path}
          </code>
        )}
      </div>

      {tool_name === "write_file" && typeof args.content === "string" && (
        <pre className="max-h-56 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs font-mono text-zinc-200">
          {args.content}
        </pre>
      )}

      {tool_name === "edit_file" && (
        <div className="space-y-2">
          <div className="text-xs font-medium text-zinc-400">Target</div>
          <pre className="max-h-36 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-2.5 text-xs font-mono text-red-300">
            {String(args.target ?? "")}
          </pre>
          <div className="text-xs font-medium text-zinc-400">Replacement</div>
          <pre className="max-h-36 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-2.5 text-xs font-mono text-emerald-300">
            {String(args.replacement ?? "")}
          </pre>
        </div>
      )}

      {tool_name === "run_safe_command" && (
        <pre className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs font-mono text-zinc-200">
          {String(args.command ?? "")}
        </pre>
      )}

      <div className="mt-3 flex items-center gap-2">
        <button
          type="button"
          disabled={submitting}
          onClick={() => onResolve(true)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-400 disabled:opacity-50 transition"
        >
          <Check className="h-3.5 w-3.5" /> Allow
        </button>
        <button
          type="button"
          disabled={submitting}
          onClick={() => onResolve(false)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-red-600/90 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-500 focus:outline-none focus:ring-2 focus:ring-red-400 disabled:opacity-50 transition"
        >
          <X className="h-3.5 w-3.5" /> Deny
        </button>
      </div>
    </div>
  );
}
