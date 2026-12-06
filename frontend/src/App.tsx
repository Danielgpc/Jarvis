import { useState } from "react";
import "./App.css";

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

const API = "http://127.0.0.1:8000";

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  async function sendMessage() {
    const text = input.trim();
    if (!text || busy) return;

    const updated = [...messages, { role: "user" as const, content: text }];
    setMessages(updated);
    setInput("");
    setBusy(true);

    try {
      const response = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          history: messages,
        }),
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Request failed");

      setMessages([
        ...updated,
        { role: "assistant", content: data.reply },
      ]);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Something went wrong";
      setMessages([
        ...updated,
        { role: "assistant", content: `Error: ${message}` },
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app">
      <header>
        <h1>JARVIS</h1>
        <p>Local Ollama assistant</p>
      </header>

      <section className="messages">
        {messages.length === 0 && (
          <div className="empty">What can I help you with?</div>
        )}
        {messages.map((message, index) => (
          <div className={`message ${message.role}`} key={index}>
            {message.content}
          </div>
        ))}
        {busy && <div className="status">Thinking...</div>}
      </section>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          void sendMessage();
        }}
      >
        <input
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Message JARVIS..."
          disabled={busy}
        />
        <button disabled={busy || !input.trim()}>Send</button>
      </form>
    </main>
  );
}
