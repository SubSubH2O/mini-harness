"""Context engineering: token estimation and two-tier message compaction."""

from collections.abc import Callable

from mini_harness.models import Message

_COMPACTED_PREFIX = "[Compacted:"
_MIN_TOOL_CHARS_TO_PRUNE = 80


def estimate_message_tokens(message: Message) -> int:
    """Estimate tokens for a single message (~4 chars/token + framing overhead)."""
    chars = len(message.content) + len(message.tool_name or "")
    return (chars + 3) // 4 + 4


def estimate_tokens(messages: list[Message]) -> int:
    """Estimate total tokens across a conversation history."""
    return sum(estimate_message_tokens(msg) for msg in messages)


def _prune_tool_outputs(messages: list[Message]) -> list[Message]:
    pruned: list[Message] = []
    for msg in messages:
        if (
            msg.role == "tool"
            and len(msg.content) > _MIN_TOOL_CHARS_TO_PRUNE
            and not msg.content.startswith(_COMPACTED_PREFIX)
        ):
            label = msg.tool_name or "tool"
            pruned.append(
                Message(
                    role="tool",
                    tool_name=msg.tool_name,
                    content=f"{_COMPACTED_PREFIX} {label} output ({len(msg.content):,} chars)]",
                )
            )
        else:
            pruned.append(msg)
    return pruned


def compact_messages(
    messages: list[Message],
    max_tokens: int,
    trigger_ratio: float = 0.8,
    keep_recent: int = 6,
    summarizer: Callable[[list[Message]], str] | None = None,
) -> list[Message]:
    """Compact conversation history using threshold-triggered two-tier compaction.

    1. Below ``trigger_ratio * max_tokens``: returns messages unchanged (KV-cache friendly).
    2. Protects leading ``system`` messages and the last ``keep_recent`` messages.
    3. Tier 1: replaces old ``tool`` outputs with short stubs (zero LLM cost).
    4. Tier 2: summarizes older middle turns via ``summarizer`` if still over budget,
       or drops oldest middle messages when no summarizer is provided.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 < trigger_ratio <= 1.0:
        raise ValueError("trigger_ratio must be in (0, 1.0]")

    if estimate_tokens(messages) <= int(max_tokens * trigger_ratio):
        return list(messages)

    split_idx = 0
    while split_idx < len(messages) and messages[split_idx].role == "system":
        split_idx += 1

    head = list(messages[:split_idx])
    rest = list(messages[split_idx:])

    if keep_recent > 0 and len(rest) > keep_recent:
        middle = rest[:-keep_recent]
        tail = rest[-keep_recent:]
    else:
        return list(messages)

    # Tier 1: prune old tool observations first.
    pruned_middle = _prune_tool_outputs(middle)
    compacted = [*head, *pruned_middle, *tail]
    if estimate_tokens(compacted) <= max_tokens:
        return compacted

    # Tier 2: summarize older middle turns if a summarizer is available.
    if summarizer is not None:
        summary_text = summarizer(pruned_middle).strip()
        if summary_text:
            summary_msg = Message(
                role="user",
                content=f"[Conversation Summary]\n{summary_text}",
            )
            return [*head, summary_msg, *tail]

    # Fallback when no summarizer is provided: drop oldest middle messages.
    while pruned_middle and estimate_tokens([*head, *pruned_middle, *tail]) > max_tokens:
        pruned_middle.pop(0)
    return [*head, *pruned_middle, *tail]
