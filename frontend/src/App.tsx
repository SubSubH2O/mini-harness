import { useEffect, useState } from "react";
import { FolderOpen, Plus, Send, PanelRight } from "lucide-react";
import { ConfirmCard } from "./components/ConfirmCard";
import { FolderPickerModal } from "./components/FolderPickerModal";
import { extractDisplayText, MessageContent } from "./components/MessageContent";
import { StepTimeline } from "./components/StepTimeline";
import type { ChatMessage, PendingConfirm, SessionSummary, StepLog } from "./types";

const SLASH_COMMANDS = [
  { cmd: "/compact", desc: "Prune older tool outputs from history" },
  { cmd: "/quit", desc: "Close active session" },
];

function formatToolStatus(toolName: string, args: Record<string, unknown>): string {
  if (toolName === "list_files") return `Listing ${String(args.path ?? ".")}...`;
  if (toolName === "read_file") return `Reading ${String(args.path ?? "file")}...`;
  if (toolName === "search_text") return `Searching "${String(args.query ?? "")}"...`;
  if (toolName === "retrieve_docs") return `Retrieving docs for "${String(args.query ?? "")}"...`;
  if (toolName === "calculate_capacity") return "Calculating QPS & storage capacity...";
  if (toolName === "write_file") return `Writing ${String(args.path ?? "file")}...`;
  if (toolName === "edit_file") return `Editing ${String(args.path ?? "file")}...`;
  if (toolName === "run_safe_command") return `Running ${String(args.command ?? "command")}...`;
  return `Running ${toolName}...`;
}

export function App() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [selectedWorkspace, setSelectedWorkspace] = useState<string>("");
  const [pickerOpen, setPickerOpen] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [steps, setSteps] = useState<StepLog[]>([]);
  const [goal, setGoal] = useState("");
  const [running, setRunning] = useState(false);
  const [statusLine, setStatusLine] = useState<string | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const activeSession = sessions.find((s) => s.id === activeId) ?? null;

  const matchingCommands = goal.startsWith("/")
    ? SLASH_COMMANDS.filter((c) => c.cmd.startsWith(goal.trim().toLowerCase()))
    : [];

  async function refreshSessions() {
    const res = await fetch("/api/sessions");
    if (res.ok) {
      const data = (await res.json()) as SessionSummary[];
      setSessions(data);
    }
  }

  async function selectSession(id: string) {
    setErrorMsg(null);
    setActiveId(id);
    const res = await fetch(`/api/sessions/${id}`);
    if (!res.ok) return;
    const data = (await res.json()) as { messages: ChatMessage[] };
    setMessages(data.messages);
    setSteps([]);
  }

  async function createSession(workspacePath?: string) {
    setErrorMsg(null);
    const ws = workspacePath ?? (selectedWorkspace || null);
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workspace_root: ws }),
    });
    if (!res.ok) {
      const err = (await res.json()) as { detail?: string };
      setErrorMsg(err.detail ?? "Failed to create session");
      return;
    }
    const created = (await res.json()) as SessionSummary;
    setSelectedWorkspace(created.workspace_root);
    await refreshSessions();
    await selectSession(created.id);
  }

  async function resolveConfirm(allow: boolean) {
    if (!activeId) return;
    setConfirmBusy(true);
    try {
      await fetch(`/api/sessions/${activeId}/confirm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ allow }),
      });
      setPendingConfirm(null);
      setStatusLine(allow ? "Running approved tool..." : "Tool denied, continuing...");
    } finally {
      setConfirmBusy(false);
    }
  }

  async function handleSlashCommand(cmd: string): Promise<boolean> {
    if (!activeId) return false;
    const lower = cmd.toLowerCase();
    if (lower === "/quit" || lower === "/exit") {
      setActiveId(null);
      setMessages([]);
      setSteps([]);
      setStatusLine(null);
      return true;
    }
    if (lower === "/compact") {
      setStatusLine("Compacting history...");
      const res = await fetch(`/api/sessions/${activeId}/compact`, { method: "POST" });
      if (res.ok) {
        const data = (await res.json()) as {
          before_tokens: number;
          after_tokens: number;
          messages: ChatMessage[];
        };
        setMessages(data.messages);
        setStatusLine(`Compacted ~${data.before_tokens} → ~${data.after_tokens} tokens.`);
      }
      return true;
    }
    return false;
  }

  async function submitText(rawText: string) {
    if (!activeId || !rawText.trim() || running) return;
    const promptText = rawText.trim();
    setGoal("");
    setErrorMsg(null);

    if (promptText.startsWith("/")) {
      const handled = await handleSlashCommand(promptText);
      if (handled) return;
    }

    setRunning(true);
    setStatusLine("Thinking...");
    setSteps([]);
    setMessages((prev) => [...prev, { role: "user", content: promptText }]);

    try {
      const res = await fetch(`/api/sessions/${activeId}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal: promptText }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`Request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() ?? "";

        for (const block of blocks) {
          if (!block.trim()) continue;
          let eventName = "";
          let dataStr = "{}";
          for (const line of block.split("\n")) {
            if (line.startsWith("event: ")) eventName = line.slice(7).trim();
            if (line.startsWith("data: ")) dataStr = line.slice(6).trim();
          }
          const payload = JSON.parse(dataStr);
          if (eventName === "tool_start") {
            setStatusLine(formatToolStatus(payload.tool_name, payload.arguments ?? {}));
          } else if (eventName === "step") {
            setSteps((prev) => [...prev, payload as StepLog]);
            if (payload.decision_type === "tool_call") {
              setStatusLine("Thinking...");
            }
          } else if (eventName === "confirm_required") {
            setStatusLine(`Waiting for approval: ${payload.tool_name}...`);
            setPendingConfirm(payload as PendingConfirm);
          } else if (eventName === "done") {
            setMessages(payload.messages as ChatMessage[]);
            await refreshSessions();
          } else if (eventName === "error") {
            setErrorMsg(payload.message ?? "Agent error");
          }
        }
      }
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setRunning(false);
      setStatusLine(null);
      setPendingConfirm(null);
    }
  }

  useEffect(() => {
    refreshSessions();
  }, []);

  const visibleMessages = messages.filter(
    (m) =>
      (m.role === "user" || m.role === "assistant") &&
      extractDisplayText(m.content).trim().length > 0
  );

  return (
    <div
      className={`grid h-screen bg-zinc-950 text-zinc-100 ${
        showSteps ? "grid-cols-[260px_1fr_340px]" : "grid-cols-[260px_1fr]"
      }`}
    >
      <aside className="flex flex-col border-r border-zinc-800 bg-zinc-900/70 overflow-hidden">
        <div className="border-b border-zinc-800 px-4 py-3.5 font-semibold tracking-tight">
          mini-harness
        </div>

        <div className="space-y-2 border-b border-zinc-800 p-3">
          <button
            type="button"
            onClick={() => setPickerOpen(true)}
            title={selectedWorkspace || "Default workspace"}
            className="flex w-full items-center gap-2 rounded-lg border border-zinc-700/80 bg-zinc-950/60 px-3 py-2 text-left text-xs text-zinc-300 hover:bg-zinc-800 transition"
          >
            <FolderOpen className="h-3.5 w-3.5 text-blue-400 shrink-0" />
            <span className="truncate">
              {selectedWorkspace
                ? selectedWorkspace.split("/").pop()
                : "Choose Workspace..."}
            </span>
          </button>
          <button
            type="button"
            onClick={() => createSession()}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-400 transition"
          >
            <Plus className="h-3.5 w-3.5" /> New Session
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {sessions.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => selectSession(s.id)}
              className={`w-full rounded-lg border px-3 py-2 text-left transition ${
                s.id === activeId
                  ? "border-blue-500/60 bg-zinc-800/90"
                  : "border-transparent hover:bg-zinc-800/50"
              }`}
            >
              <div className="truncate text-xs font-medium text-zinc-100">
                {s.title}
              </div>
              <div
                className="mt-0.5 truncate text-[11px] text-zinc-500"
                title={s.workspace_root}
              >
                {s.workspace_root.split("/").pop()}
              </div>
            </button>
          ))}
        </div>
      </aside>

      <main className="relative flex flex-col h-screen overflow-hidden">
        <header className="flex items-center justify-between gap-3 border-b border-zinc-800 bg-zinc-900/50 px-5 py-2.5 min-h-[45px]">
          <span className="truncate text-xs text-zinc-400 font-mono">
            {activeSession ? activeSession.workspace_root : ""}
          </span>
          <button
            type="button"
            onClick={() => setShowSteps((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
              showSteps
                ? "border-blue-500/50 bg-blue-600/20 text-blue-300"
                : "border-zinc-700/80 bg-zinc-900 text-zinc-300 hover:bg-zinc-800"
            }`}
          >
            <PanelRight className="h-3.5 w-3.5" />
            <span>Steps{steps.length > 0 ? ` (${steps.length})` : ""}</span>
          </button>
        </header>

        {errorMsg && (
          <div className="border-b border-red-500/40 bg-red-950/50 px-5 py-2 text-xs text-red-300">
            {errorMsg}
          </div>
        )}

        <div className="flex-1 overflow-y-auto px-6 py-5 flex flex-col gap-3">
          {visibleMessages.map((m, idx) => (
            <div
              key={idx}
              className={`max-w-[78%] rounded-2xl border px-4 py-2.5 shadow-xs ${
                m.role === "user"
                  ? "self-end rounded-br-sm border-blue-500/40 bg-blue-600/20 text-zinc-100"
                  : "self-start rounded-bl-sm border-zinc-800 bg-zinc-900/90 text-zinc-200"
              }`}
            >
              <MessageContent content={m.content} />
            </div>
          ))}

          {pendingConfirm && (
            <ConfirmCard
              pending={pendingConfirm}
              onResolve={resolveConfirm}
              submitting={confirmBusy}
            />
          )}
        </div>

        {statusLine && (
          <div className="flex items-center gap-2 border-t border-zinc-800/80 bg-zinc-900/40 px-5 py-2 text-xs text-zinc-400">
            <span className="h-2 w-2 rounded-full bg-blue-400 animate-pulse" />
            <span>{statusLine}</span>
          </div>
        )}

        <div className="relative border-t border-zinc-800 bg-zinc-900/60 px-5 py-3">
          {activeId && matchingCommands.length > 0 && (
            <div
              role="listbox"
              aria-label="Slash commands"
              className="absolute bottom-full left-5 mb-2 w-80 rounded-xl border border-zinc-700 bg-zinc-900 p-1.5 shadow-2xl"
            >
              {matchingCommands.map((item) => (
                <button
                  key={item.cmd}
                  type="button"
                  onClick={() => submitText(item.cmd)}
                  className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs hover:bg-zinc-800 transition"
                >
                  <span className="font-mono font-semibold text-blue-300">
                    {item.cmd}
                  </span>
                  <span className="text-zinc-400">{item.desc}</span>
                </button>
              ))}
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitText(goal);
            }}
            className="flex items-center gap-2.5"
          >
            <input
              type="text"
              placeholder={activeId ? "Input here..." : ""}
              disabled={!activeId || running}
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              className="flex-1 rounded-xl border border-zinc-700/80 bg-zinc-950 px-3.5 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-blue-500 focus:outline-none disabled:opacity-50"
            />
            <button
              type="submit"
              disabled={!activeId || running || !goal.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-400 disabled:opacity-50 transition"
            >
              <Send className="h-3.5 w-3.5" />
              {running ? "Running..." : "Send"}
            </button>
          </form>
        </div>
      </main>

      {showSteps && (
        <aside className="flex flex-col border-l border-zinc-800 bg-zinc-900/70 overflow-hidden">
          <StepTimeline steps={steps} />
        </aside>
      )}

      {pickerOpen && (
        <FolderPickerModal
          initialPath={selectedWorkspace || undefined}
          onSelect={(path) => {
            setSelectedWorkspace(path);
            setPickerOpen(false);
          }}
          onClose={() => setPickerOpen(false)}
        />
      )}
    </div>
  );
}
