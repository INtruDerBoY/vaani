import React, { useState, useEffect, useRef } from 'react';
import Login from './Login.jsx';
import Sidebar from './Sidebar.jsx';
import Chat from './Chat.jsx';
import Admin from './Admin.jsx';
import { apiUrl } from './api.js';

function safeParseUser() {
  try {
    const raw = localStorage.getItem('user');
    return raw ? JSON.parse(raw) : null;
  } catch {
    localStorage.removeItem('user');
    return null;
  }
}

export default function App() {
  const [token, setToken] = useState(localStorage.getItem('token') || '');
  const [user, setUser] = useState(safeParseUser);
  const [chats, setChats] = useState([]);
  const [chatsLoaded, setChatsLoaded] = useState(false);
  const [activeChatId, setActiveChatId] = useState(null);
  const [currentTab, setCurrentTab] = useState('chat'); // 'chat' or 'admin'
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const creatingChatRef = useRef(false);

  // Load user profile if token exists (only log out on explicit 401 Unauthorized)
  useEffect(() => {
    if (!token) return;
    fetch(apiUrl('/auth/me'), {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => {
        if (res.status === 401) {
          handleLogout();
          return null;
        }
        if (!res.ok) return null;
        return res.json();
      })
      .then((data) => {
        if (data?.id) {
          setUser(data);
          localStorage.setItem('user', JSON.stringify(data));
        }
      })
      .catch((err) => console.error('Profile check error:', err));
  }, [token]);

  // Load chat conversations
  const loadChats = () => {
    if (!token) return;
    fetch(apiUrl('/chats'), {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => {
        if (res.status === 401) {
          handleLogout();
          return null;
        }
        if (!res.ok) return null;
        return res.json();
      })
      .then((data) => {
        if (Array.isArray(data)) {
          setChats(data);
          if (data.length > 0 && !activeChatId) {
            setActiveChatId(data[0].id);
          }
        }
      })
      .catch((err) => console.error(err))
      .finally(() => setChatsLoaded(true));
  };

  useEffect(() => {
    if (token) {
      setChatsLoaded(false);
      loadChats();
    } else {
      setChatsLoaded(false);
    }
  }, [token]);

  const handleLogin = (newToken, newRole, userData) => {
    setToken(newToken);
    setUser(userData);
    localStorage.setItem('token', newToken);
    localStorage.setItem('user', JSON.stringify(userData));
  };

  const handleLogout = () => {
    setToken('');
    setUser(null);
    setChats([]);
    setChatsLoaded(false);
    setActiveChatId(null);
    localStorage.removeItem('token');
    localStorage.removeItem('user');
  };

  const handleNewChat = async () => {
    if (!token || creatingChatRef.current) return null;
    creatingChatRef.current = true;
    try {
      const res = await fetch(apiUrl('/chats'), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ title: 'New Chat' }),
      });
      if (!res.ok) return null;
      const data = await res.json();
      if (!data?.id) return null;
      setChats((prev) => [data, ...prev.filter((c) => c?.id && c.id !== data.id)]);
      setActiveChatId(data.id);
      setCurrentTab('chat');
      return data.id;
    } catch (err) {
      console.error(err);
      return null;
    } finally {
      creatingChatRef.current = false;
    }
  };

  // Auto-create an initial chat once chat list finishes loading (never during render)
  useEffect(() => {
    if (token && chatsLoaded && currentTab === 'chat' && chats.length === 0 && !activeChatId) {
      handleNewChat();
    }
  }, [token, chatsLoaded, currentTab, chats.length, activeChatId]);

  const handleDeleteChat = async (id) => {
    try {
      await fetch(apiUrl(`/chats/${id}`), {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${token}` },
      });
      const remaining = chats.filter((c) => c.id !== id);
      setChats(remaining);
      if (activeChatId === id) {
        setActiveChatId(remaining.length > 0 ? remaining[0].id : null);
      }
    } catch (err) {
      console.error(err);
    }
  };

  // If not logged in, display the Login screen
  if (!token) {
    return (
      <>
        <div className="watermark" />
        <Login onLogin={handleLogin} />
      </>
    );
  }

  return (
    <>
      {/* Background Watermark Logo */}
      <div className="watermark" />

      <div className="app-wrapper">
        <Sidebar
          chats={chats}
          activeChatId={activeChatId}
          onSelectChat={(id) => {
            setActiveChatId(id);
            setCurrentTab('chat');
          }}
          onNewChat={handleNewChat}
          onDeleteChat={handleDeleteChat}
          user={user}
          currentTab={currentTab}
          onSelectTab={setCurrentTab}
          onLogout={handleLogout}
          isOpen={isSidebarOpen}
          onCloseMobile={() => setIsSidebarOpen(false)}
        />

        {currentTab === 'admin' && user?.role === 'admin' ? (
          <Admin token={token} onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)} />
        ) : (
          <Chat
            chatId={activeChatId}
            token={token}
            onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)}
            onEnsureChat={handleNewChat}
          />
        )}
      </div>
    </>
  );
}
