import React, { useState, useEffect, useRef } from 'react';
import { apiUrl } from './api.js';

// Formatter to render bold, italic, code, and document citations cleanly
function parseInlineFormatting(str) {
  if (!str) return null;
  const regex = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|(?:\[|【)[^\]】]+\.pdf[^\]】]*(?:\]|】))/g;
  let lastIndex = 0;
  const nodes = [];
  let match;
  let keyIdx = 0;

  while ((match = regex.exec(str)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(str.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(<strong key={`b-${keyIdx++}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(<em key={`i-${keyIdx++}`}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(<code key={`c-${keyIdx++}`} className="inline-code">{token.slice(1, -1)}</code>);
    } else if ((token.startsWith('[') && token.endsWith(']')) || (token.startsWith('【') && token.endsWith('】'))) {
      const citeText = token.slice(1, -1).trim();
      nodes.push(
        <span key={`cite-${keyIdx++}`} className="inline-citation" title="Official Document Citation">
          📄 {citeText}
        </span>
      );
    }
    lastIndex = regex.lastIndex;
  }
  if (lastIndex < str.length) {
    nodes.push(str.slice(lastIndex));
  }
  return nodes;
}

function renderFormattedMessage(text) {
  if (!text) return null;
  const lines = text.split('\n');
  const elements = [];
  let currentList = null;

  const flushList = () => {
    if (currentList) {
      if (currentList.type === 'ol') {
        elements.push(
          <ol key={`ol-${elements.length}`} className="msg-ol">
            {currentList.items.map((item, i) => (
              <li key={i}>{parseInlineFormatting(item)}</li>
            ))}
          </ol>
        );
      } else {
        elements.push(
          <ul key={`ul-${elements.length}`} className="msg-ul">
            {currentList.items.map((item, i) => (
              <li key={i}>{parseInlineFormatting(item)}</li>
            ))}
          </ul>
        );
      }
      currentList = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      flushList();
      continue;
    }

    // Heading (e.g. ### Heading)
    const headerMatch = trimmed.match(/^#{1,4}\s+(.*)/);
    if (headerMatch) {
      flushList();
      elements.push(
        <h4 key={`h-${i}`} className="msg-heading">
          {parseInlineFormatting(headerMatch[1])}
        </h4>
      );
      continue;
    }

    // Bullet points (•, -, *)
    const bulletMatch = trimmed.match(/^[-*•]\s+(.*)/);
    if (bulletMatch) {
      if (!currentList || currentList.type !== 'ul') {
        flushList();
        currentList = { type: 'ul', items: [] };
      }
      currentList.items.push(bulletMatch[1]);
      continue;
    }

    // Numbered lists (1. 2. or 1) 2))
    const numMatch = trimmed.match(/^\d+[.)]\s+(.*)/);
    if (numMatch) {
      if (!currentList || currentList.type !== 'ol') {
        flushList();
        currentList = { type: 'ol', items: [] };
      }
      currentList.items.push(numMatch[1]);
      continue;
    }

    // Standard paragraph
    flushList();
    elements.push(
      <p key={`p-${i}`} className="msg-paragraph">
        {parseInlineFormatting(trimmed)}
      </p>
    );
  }

  flushList();
  return elements;
}

export default function Chat({
  chatId,
  token,
  onToggleSidebar,
  onEnsureChat,
}) {
  const [language, setLanguage] = useState('auto');
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState(null);
  const messagesEndRef = useRef(null);

  const sampleQuestions = {
    auto: [
      'What is the annual tuition fee and cutoff for B.Tech CSE?',
      'शिवाजी बॉयज़ हॉस्टल की कुल फीस कितनी है?',
      'Odd semester ki classes kab se start hongi?',
      'Who is the Head of Department for Computer Science & Engineering?',
    ],
    en: [
      'What is the annual tuition fee and cutoff for B.Tech CSE?',
      'What are the hostel and mess fees for 2026-27?',
      'Who is the Head of Department for Computer Science & Engineering?',
      'What was the highest salary package in campus placements?',
    ],
    hi: [
      'शिवाजी बॉयज़ हॉस्टल की कुल फीस कितनी है?',
      'बी.टेक सीएसई (CSE) की फीस और कटऑफ क्या है?',
      '2026 में ऑड सेमेस्टर की कक्षाएं कब शुरू होंगी?',
      'कैंपस प्लेसमेंट में सबसे ज्यादा पैकेज कितना मिला?',
    ],
    hinglish: [
      'Shivaji boys hostel ki total fees kitni hai?',
      'B.Tech CSE ki fees aur cutoff kitni hai?',
      'Odd semester ki classes kab start hongi?',
      'Campus placements me highest package kitna mila?',
    ],
  };

  const inputPlaceholders = {
    auto: 'Ask in English, हिन्दी, or Hinglish...',
    en: 'Ask a question in English...',
    hi: 'हिन्दी में अपना सवाल पूछें...',
    hinglish: 'Hinglish me apna sawal puchiye...',
  };

  // Fetch chat history
  useEffect(() => {
    if (!chatId) {
      setMessages([]);
      return;
    }
    fetch(apiUrl(`/chats/${chatId}/messages`), {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data)) setMessages(data);
      })
      .catch((err) => console.error(err));
  }, [chatId, token]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const handleSend = async (questionText) => {
    const query = questionText || input;
    if (!query.trim() || loading) return;

    const userMessage = { id: Date.now(), role: 'user', content: query };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      let targetChatId = chatId;
      if (!targetChatId && onEnsureChat) {
        targetChatId = await onEnsureChat();
      }
      if (!targetChatId) {
        throw new Error('Could not connect to chat session. Please wait a moment and try again.');
      }

      const res = await fetch(apiUrl(`/chats/${targetChatId}/ask`), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ question: query, language }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to get answer');

      const botMessage = {
        id: data.message_id,
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
      };
      setMessages((prev) => [...prev, botMessage]);
    } catch (err) {
      const errorMsg =
        err?.message && err.message !== 'Failed to fetch'
          ? err.message
          : 'Unable to reach CSJMU Vaani. Please try again.';
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'assistant',
          content: errorMsg,
          sources: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleFeedback = async (messageId, rating) => {
    try {
      await fetch(apiUrl(`/messages/${messageId}/feedback`), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ rating, comment: '' }),
      });
      alert(rating === 1 ? 'Thank you for your feedback!' : 'Feedback recorded.');
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <main className="chat-container">
      <div className="chat-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button
            className="btn-secondary"
            onClick={onToggleSidebar}
            style={{ display: 'inline-block' }}
            title="Toggle Menu"
          >
            ☰
          </button>
          <span style={{ fontWeight: 600, fontSize: '0.95rem' }}>CSJMU Vaani</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            <span>Language:</span>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              style={{
                background: 'var(--bg-card, #ffffff)',
                border: '1px solid var(--border, #cbd5e1)',
                color: 'var(--text-main, #0f172a)',
                borderRadius: 6,
                padding: '4px 8px',
                fontSize: '0.8rem',
                cursor: 'pointer',
                fontWeight: 500,
              }}
            >
              <option value="auto">🌐 Auto Detect</option>
              <option value="en">🇬🇧 English</option>
              <option value="hi">🇮🇳 हिन्दी (Hindi)</option>
              <option value="hinglish">🗣️ Hinglish</option>
            </select>
          </div>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            Powered by RAG & Groq
          </span>
        </div>
      </div>

      <div className="chat-messages">
        <div className="disclaimer-banner">
          Answers are generated from official college documents. Available in English, हिन्दी, and Hinglish.
        </div>

        {messages.length === 0 && (
          <div style={{ margin: 'auto', textAlign: 'center', maxWidth: 450, padding: 20 }}>
            <h3 style={{ marginBottom: 8, fontSize: '1.1rem' }}>How can I help you today?</h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: 16 }}>
              Ask questions in English, हिन्दी, or Hinglish about admissions, fees, syllabus, exams, and hostels.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {(sampleQuestions[language] || sampleQuestions.auto).map((sample, idx) => (
                <button
                  key={idx}
                  className="btn-secondary"
                  style={{ textAlign: 'left', fontSize: '0.85rem' }}
                  onClick={() => handleSend(sample)}
                >
                  "{sample}"
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`message-card ${m.role}`}>
            {m.role === 'assistant' && (
              <div className="message-sender">
                <span className="sender-avatar">🎓</span>
                <span className="sender-name">CSJMU Vaani</span>
              </div>
            )}
            <div className="message-body">
              {m.role === 'assistant' ? (
                renderFormattedMessage(m.content)
              ) : (
                <p style={{ whiteSpace: 'pre-wrap' }}>{m.content}</p>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="message-card assistant">
            <div className="message-sender">
              <span className="sender-avatar">🎓</span>
              <span className="sender-name">CSJMU Vaani</span>
            </div>
            <div className="loading-dots">
              <div className="dot"></div>
              <div className="dot"></div>
              <div className="dot"></div>
              <span className="loading-text">Consulting official documents...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Citation Snippet Modal */}
      {selectedCitation && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.3)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: 16,
          }}
          onClick={() => setSelectedCitation(null)}
        >
          <div
            className="auth-card"
            style={{ maxWidth: 500, margin: 0 }}
            onClick={(e) => e.stopPropagation()}
          >
            <h3 style={{ fontSize: '1rem', marginBottom: 8, color: 'var(--accent)' }}>
              📄 {selectedCitation.document} — Page {selectedCitation.page}
            </h3>
            <p
              style={{
                fontSize: '0.88rem',
                background: 'var(--bg-main)',
                padding: 12,
                borderRadius: 6,
                border: '1px solid var(--border)',
                lineHeight: 1.6,
                whiteSpace: 'pre-wrap',
              }}
            >
              {selectedCitation.snippet}
            </p>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 14 }}>
              <a
                href={apiUrl(`/uploads/${encodeURIComponent(selectedCitation.document)}#page=${selectedCitation.page}`)}
                target="_blank"
                rel="noreferrer"
                className="btn-primary"
                style={{ textDecoration: 'none', fontSize: '0.82rem', padding: '6px 12px' }}
              >
                Open PDF at Page {selectedCitation.page} ↗
              </a>
              <button
                className="btn-secondary"
                onClick={() => setSelectedCitation(null)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Input Form */}
      <form
        className="chat-input-bar"
        onSubmit={(e) => {
          e.preventDefault();
          handleSend();
        }}
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={inputPlaceholders[language] || inputPlaceholders.auto}
          disabled={loading}
        />
        <button
          type="submit"
          className="btn-primary"
          disabled={loading || !input.trim()}
        >
          Send
        </button>
      </form>
    </main>
  );
}
