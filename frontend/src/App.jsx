import React, { useState, useEffect } from 'react';
import Login from './Login.jsx';
import Sidebar from './Sidebar.jsx';
import Chat from './Chat.jsx';
import Admin from './Admin.jsx';

export default function App() {
  const [token, setToken] = useState(localStorage.getItem('token') || '');
  const [user, setUser] = useState(
    localStorage.getItem('user') ? JSON.parse(localStorage.getItem('user')) : null
  );
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState(null);
  const [currentTab, setCurrentTab] = useState('chat'); // 'chat' or 'admin'
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  // Load user profile if token exists
  useEffect(() => {
    if (!token) return;
    fetch('/auth/me', {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => {
        if (!res.ok) throw new Error('Session expired');
        return res.json();
      })
      .then((data) => {
        setUser(data);
        localStorage.setItem('user', JSON.stringify(data));
      })
      .catch(() => handleLogout());
  }, [token]);

  // Load chat conversations
  const loadChats = () => {
    if (!token) return;
    fetch('/chats', {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data)) {
          setChats(data);
          if (data.length > 0 && !activeChatId) {
            setActiveChatId(data[0].id);
          }
        }
      })
      .catch((err) => console.error(err));
  };

  useEffect(() => {
    if (token) loadChats();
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
    setActiveChatId(null);
    localStorage.removeItem('token');
    localStorage.removeItem('user');
  };

  const handleNewChat = async () => {
    try {
      const res = await fetch('/chats', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ title: 'New Chat' }),
      });
      const data = await res.json();
      setChats((prev) => [data, ...prev]);
      setActiveChatId(data.id);
      setCurrentTab('chat');
    } catch (err) {
      console.error(err);
    }
  };

  const handleDeleteChat = async (id) => {
    try {
      await fetch(`/chats/${id}`, {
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

  // Ensure there is at least one active chat when entering chat view
  if (currentTab === 'chat' && chats.length === 0 && !activeChatId) {
    handleNewChat();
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
          />
        )}
      </div>
    </>
  );
}
