import { useEffect, useId, useState } from "react";
import { Maximize2, ZoomIn, ZoomOut, RotateCcw, Copy, Check, X } from "lucide-react";
import { marked } from "marked";
import mermaid from "mermaid";

mermaid.initialize({ startOnLoad: false, theme: "dark" });
marked.setOptions({ gfm: true, breaks: true });

function MermaidBlock({ code }: { code: string }) {
  const uid = useId().replace(/:/g, "");
  const [svg, setSvg] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;
    mermaid
      .render(`m_${uid}`, code)
      .then((res) => {
        if (active) {
          setSvg(res.svg);
          setErr(null);
        }
      })
      .catch((e) => {
        if (active) setErr(String(e));
      });
    return () => {
      active = false;
    };
  }, [code, uid]);

  function copyCode() {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  if (err) {
    return (
      <pre className="my-2 rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs overflow-x-auto">
        <code>{code}</code>
      </pre>
    );
  }

  return (
    <>
      <div className="my-2.5 rounded-lg border border-zinc-800 bg-zinc-950">
        <div className="flex items-center justify-end gap-1 border-b border-zinc-800/80 px-2.5 py-1.5">
          <button
            type="button"
            onClick={copyCode}
            title="Copy Mermaid"
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition"
          >
            {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setExpanded(true);
            }}
            title="Expand diagram"
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition"
          >
            <Maximize2 className="h-3 w-3" />
            <span>Expand</span>
          </button>
        </div>
        <div
          className="overflow-x-auto p-3"
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      </div>

      {expanded && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Expanded architecture diagram"
          className="fixed inset-0 z-50 flex flex-col bg-zinc-950/95 backdrop-blur-xs"
        >
          <div className="flex items-center justify-end gap-2 border-b border-zinc-800 px-5 py-3">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.4, +(z - 0.2).toFixed(1)))}
              title="Zoom out"
              className="rounded-lg border border-zinc-700 p-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              <ZoomOut className="h-4 w-4" />
            </button>
            <span className="w-12 text-center text-xs text-zinc-400">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.6, +(z + 0.2).toFixed(1)))}
              title="Zoom in"
              className="rounded-lg border border-zinc-700 p-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              <ZoomIn className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              title="Reset zoom"
              className="rounded-lg border border-zinc-700 p-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setExpanded(false)}
              title="Close"
              className="ml-2 rounded-lg border border-zinc-700 p-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="flex-1 overflow-auto p-6 flex items-center justify-center">
            <div
              style={{ transform: `scale(${zoom})`, transformOrigin: "center" }}
              className="transition-transform"
              dangerouslySetInnerHTML={{ __html: svg }}
            />
          </div>
        </div>
      )}
    </>
  );
}

export function extractDisplayText(raw: string): string {
  let current = raw;
  for (let i = 0; i < 3; i += 1) {
    const trimmed = current.trim();
    if (!trimmed.startsWith("{")) break;
    try {
      const parsed = JSON.parse(trimmed) as {
        type?: string;
        final_answer?: string;
      };
      if (parsed.type === "final_answer" && parsed.final_answer) {
        current = parsed.final_answer;
        continue;
      }
      if (parsed.type === "tool_call") {
        return "";
      }
      break;
    } catch {
      break;
    }
  }
  return current;
}

export function MessageContent({ content }: { content: string }) {
  const text = extractDisplayText(content);
  if (!text) return null;

  const segments = text.split(/(```mermaid[\s\S]*?```)/g);
  return (
    <div className="prose-chat text-sm">
      {segments.map((part, idx) => {
        if (part.startsWith("```mermaid")) {
          const code = part.replace(/^```mermaid\s*/, "").replace(/\s*```$/, "");
          return <MermaidBlock key={idx} code={code} />;
        }
        if (!part.trim()) return null;
        const html = marked.parse(part, { async: false }) as string;
        return <div key={idx} dangerouslySetInnerHTML={{ __html: html }} />;
      })}
    </div>
  );
}
