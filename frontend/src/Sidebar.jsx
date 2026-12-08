import React from 'react';

export default function Sidebar({
  chats,
  activeChatId,
  onSelectChat,
  onNewChat,
  onDeleteChat,
  user,
  currentTab,
  onSelectTab,
  onLogout,
  isOpen,
  onCloseMobile,
}) {
  return (
    <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
      <div className="sidebar-header">
        <img src="/logo.png" alt="Logo" />
        <h2>CSJMU Vaani</h2>
      </div>

      {user?.role === 'admin' && (
        <div style={{ display: 'flex', gap: 6, padding: '10px 16px 0 16px' }}>
          <button
            className={`btn-secondary ${currentTab === 'chat' ? 'btn-primary' : ''}`}
            style={{ flex: 1, padding: '6px 8px', fontSize: '0.8rem' }}
            onClick={() => { onSelectTab('chat'); if (onCloseMobile) onCloseMobile(); }}
          >
            Chat
          </button>
          <button
            className={`btn-secondary ${currentTab === 'admin' ? 'btn-primary' : ''}`}
            style={{ flex: 1, padding: '6px 8px', fontSize: '0.8rem' }}
            onClick={() => { onSelectTab('admin'); if (onCloseMobile) onCloseMobile(); }}
          >
            Admin Panel
          </button>
        </div>
      )}

      {currentTab === 'chat' && (
        <>
          <button
            className="sidebar-new-btn"
            onClick={() => { onNewChat(); if (onCloseMobile) onCloseMobile(); }}
          >
            + New Chat
          </button>

          <div className="sidebar-list">
            {chats.map((c) => (
              <div
                key={c.id}
                className={`sidebar-item ${c.id === activeChatId ? 'active' : ''}`}
                onClick={() => { onSelectChat(c.id); if (onCloseMobile) onCloseMobile(); }}
              >
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {c.title || 'Conversation'}
                </span>
                <button
                  type="button"
                  title="Delete chat"
                  style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: '0.9rem', padding: '0 4px' }}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (window.confirm('Delete this chat?')) onDeleteChat(c.id);
                  }}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </>
      )}

      <div className="sidebar-footer">
        <div className="user-badge">
          <strong>{user?.name || 'User'}</strong>
          <div style={{ textTransform: 'capitalize' }}>Role: {user?.role}</div>
        </div>
        <button className="btn-secondary" onClick={onLogout} style={{ width: '100%' }}>
          Sign Out
        </button>
      </div>
    </aside>
  );
}
