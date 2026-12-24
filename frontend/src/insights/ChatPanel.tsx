import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import { Bot, LoaderCircle, RotateCcw, SendHorizontal, X } from "lucide-react";
import { api, type ChatMessage, type ChatReply } from "../api";

const STORAGE_KEY = "poselytics-insights-chat";
// Earlier turns beyond this are dropped from what is sent; the server keeps nothing.
const MAX_SENT = 20;
const SUGGESTIONS = [
  "Who raised their hand most today?",
  "How long was everyone head down today?",
  "What is happening right now?",
  "Compare everyone's activity over the last 7 days",
];

function loadHistory(): ChatMessage[] {
  try {
    return JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "[]");
  } catch {
    return [];
  }
}

/** Plain text with **bold**, *italics* and "- " bullet lines: the formatting the bot uses. */
function Formatted({ text }: { text: string }) {
  const inline = (line: string) =>
    line
      .split(/(\*\*.+?\*\*|\*[^*\s][^*]*?\*)/g)
      .map((part, i) =>
        part.startsWith("**") && part.endsWith("**") && part.length > 4 ? (
          <strong key={i}>{part.slice(2, -2)}</strong>
        ) : part.startsWith("*") && part.endsWith("*") && part.length > 2 ? (
          <em key={i}>{part.slice(1, -1)}</em>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        ),
      );
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = () => {
    if (bullets.length)
      blocks.push(
        <ul key={blocks.length}>
          {bullets.map((b, i) => (
            <li key={i}>{inline(b)}</li>
          ))}
        </ul>,
      );
    bullets = [];
  };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    if (bullet) bullets.push(bullet[1]);
    else {
      flush();
      if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line)}</p>);
    }
  }
  flush();
  return <>{blocks}</>;
}

export function ChatPanel({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [status, setStatus] = useState<{
    enabled: boolean;
    model: string | null;
  } | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>(loadHistory);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const list = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!open || status) return;
    void api<{ enabled: boolean; model: string | null }>("/chat/status")
      .then(setStatus)
      .catch(() => setStatus({ enabled: false, model: null }));
  }, [open, status]);
  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);
  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
    } catch {
      // History is a convenience; the chat works without it.
    }
    if (list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [messages, busy]);

  const send = async (text: string) => {
    const question = text.trim();
    if (!question || busy) return;
    const next: ChatMessage[] = [
      ...messages,
      { role: "user", content: question },
    ];
    setMessages(next);
    setDraft("");
    setError("");
    setBusy(true);
    try {
      const result = await api<ChatReply>("/chat", {
        method: "POST",
        body: JSON.stringify({ messages: next.slice(-MAX_SENT) }),
      });
      setMessages([
        ...next,
        { role: "assistant", content: result.reply || "I have no answer." },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "The chatbot failed");
      // Keep the question so it can be retried or edited.
      setMessages(messages);
      setDraft(question);
    } finally {
      setBusy(false);
    }
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send(draft);
  };
  const enabled = status?.enabled ?? false;

  return (
    <aside
      className={`chat-panel ${open ? "open" : ""}`}
      aria-label="Insights assistant"
      aria-hidden={!open}
      inert={!open}
    >
      <header className="chat-header">
        <span className="chat-avatar">
          <Bot size={18} />
        </span>
        <div>
          <strong>Insights assistant</strong>
          <small>
            {status?.model
              ? `Answers from your insights · ${status.model}`
              : "Answers from your insights only"}
          </small>
        </div>
        {messages.length > 0 && (
          <button
            className="icon-button"
            onClick={() => {
              setMessages([]);
              setError("");
            }}
            aria-label="Start a new conversation"
            title="New conversation"
          >
            <RotateCcw size={16} />
          </button>
        )}
        <button
          className="icon-button"
          onClick={onClose}
          aria-label="Close assistant"
        >
          <X size={18} />
        </button>
      </header>
      <div className="chat-messages" ref={list} aria-live="polite">
        {status && !enabled && (
          <div className="chat-setup">
            <strong>The assistant is off</strong>
            <p>
              Set <code>CHAT_ENABLED=true</code> and <code>GROQ_API_KEY</code>{" "}
              in <code>.env</code>, then restart the backend. Your questions and
              the insights it looks up (names, activities, times) are sent to
              Groq; camera frames and face data never are.
            </p>
          </div>
        )}
        {enabled && messages.length === 0 && (
          <div className="chat-empty">
            <p>
              Ask about who did which activity, how often, for how long, or what
              is happening now.
            </p>
            <div className="chat-suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s} onClick={() => void send(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((message, i) => (
          <div key={i} className={`chat-message ${message.role}`}>
            {message.role === "assistant" ? (
              <Formatted text={message.content} />
            ) : (
              <p>{message.content}</p>
            )}
          </div>
        ))}
        {busy && (
          <div className="chat-message assistant pending">
            <LoaderCircle size={15} className="spin" />
            Looking at your insights…
          </div>
        )}
        {error && (
          <div role="alert" className="chat-error">
            {error}
          </div>
        )}
      </div>
      <form className="chat-input" onSubmit={submit}>
        <textarea
          ref={input}
          rows={1}
          value={draft}
          maxLength={4000}
          disabled={!enabled}
          placeholder={
            enabled ? "Ask about your insights…" : "Assistant is off"
          }
          aria-label="Your question"
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              void send(draft);
            }
          }}
        />
        <button
          className="button primary"
          type="submit"
          disabled={!enabled || busy || !draft.trim()}
          aria-label="Send"
        >
          <SendHorizontal size={16} />
        </button>
      </form>
    </aside>
  );
}
