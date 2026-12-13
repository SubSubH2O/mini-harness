export interface SessionSummary {
  id: string;
  title: string;
  workspace_root: string;
  model: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  total_tokens: number;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_name?: string | null;
}

export interface StepLog {
  step: number;
  thought: string;
  decision_type: "tool_call" | "final_answer";
  tool_name?: string | null;
  tool_args?: Record<string, unknown> | null;
  observation?: string | null;
  error?: string | null;
  latency_ms: number;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  } | null;
}

export interface PendingConfirm {
  tool_name: string;
  arguments: Record<string, unknown>;
}
