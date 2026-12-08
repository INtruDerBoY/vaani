import React, { useState, useEffect } from 'react';
import { apiUrl } from './api.js';

export default function Admin({ token, onToggleSidebar }) {
  const [stats, setStats] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [file, setFile] = useState(null);
  const [category, setCategory] = useState('Academics');
  const [department, setDepartment] = useState('All');
  const [year, setYear] = useState('2026');
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState('');

  const loadData = () => {
    fetch(apiUrl('/admin/stats'), {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then(async (res) => {
        if (res.status === 401 || res.status === 403) {
          setMessage('Error: Admin session expired or unauthorized for this backend. Please Sign Out and log in again as Admin.');
          return null;
        }
        if (!res.ok) return null;
        return res.json();
      })
      .then((data) => {
        if (data) setStats(data);
      })
      .catch((err) => console.error(err));

    fetch(apiUrl('/admin/documents'), {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => (res.ok ? res.json() : []))
      .then((data) => {
        if (Array.isArray(data)) setDocuments(data);
      })
      .catch((err) => console.error(err));
  };

  useEffect(() => {
    loadData();
    // Auto-poll document status every 4 seconds in case files are being ingested
    const interval = setInterval(loadData, 4000);
    return () => clearInterval(interval);
  }, [token]);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;

    setUploading(true);
    setMessage('');

    const formData = new FormData();
    formData.append('file', file);
    formData.append('category', category);
    formData.append('department', department);
    formData.append('year', year);

    try {
      const res = await fetch(apiUrl('/admin/documents'), {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      });
      const rawText = await res.text();
      let data = {};
      try {
        data = rawText ? JSON.parse(rawText) : {};
      } catch {
        data = {};
      }
      if (res.status === 401 || res.status === 403) {
        throw new Error(data.detail || 'Admin session expired or unauthorized. Please Sign Out and log back in.');
      }
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (HTTP ${res.status}). If using Render Free tier, wait 30s for server wake-up and retry.`);
      }
      setMessage('PDF uploaded successfully! Ingestion is in progress.');
      setFile(null);
      e.target.reset();
      loadData();
    } catch (err) {
      setMessage(`Error: ${err.message}`);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    if (!window.confirm('Delete this document and all its indexed vectors?')) return;
    try {
      const res = await fetch(apiUrl(`/admin/documents/${docId}`), {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        loadData();
      }
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="admin-container">
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 20 }}>
        <button className="btn-secondary" onClick={onToggleSidebar} title="Toggle Menu">
          ☰
        </button>
        <h2 style={{ fontSize: '1.25rem', fontWeight: 600 }}>University Knowledge Base Admin</h2>
      </div>

      {/* Stats Overview */}
      {stats && (
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-number">{stats.total_documents}</div>
            <div className="stat-label">Official Documents</div>
          </div>
          <div className="stat-card">
            <div className="stat-number">{stats.total_chunks}</div>
            <div className="stat-label">Indexed Passages</div>
          </div>
          <div className="stat-card">
            <div className="stat-number">{stats.total_questions_asked}</div>
            <div className="stat-label">Questions Answered</div>
          </div>
          <div className="stat-card">
            <div className="stat-number">
              {stats.positive_feedback} / {stats.negative_feedback}
            </div>
            <div className="stat-label">Helpful / Unhelpful Ratings</div>
          </div>
        </div>
      )}

      {/* Upload Form */}
      <div className="admin-card">
        <h3>Upload New College Document</h3>
        {message && (
          <div
            style={{
              padding: '8px 12px',
              borderRadius: 6,
              fontSize: '0.85rem',
              marginBottom: 14,
              backgroundColor: message.startsWith('Error') ? '#fee2e2' : '#dcfce7',
              color: message.startsWith('Error') ? '#991b1b' : '#166534',
            }}
          >
            {message}
          </div>
        )}
        <form onSubmit={handleUpload}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
            <div className="form-group">
              <label>Select PDF File</label>
              <input
                type="file"
                accept=".pdf"
                required
                onChange={(e) => setFile(e.target.files[0])}
              />
            </div>
            <div className="form-group">
              <label>Category</label>
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                <option value="Academics">Academics</option>
                <option value="Examinations">Examinations</option>
                <option value="Hostel">Hostel</option>
                <option value="Scholarships">Scholarships</option>
                <option value="Placements">Placements</option>
              </select>
            </div>
            <div className="form-group">
              <label>Department</label>
              <select value={department} onChange={(e) => setDepartment(e.target.value)}>
                <option value="All">All Departments</option>
                <option value="CSE">CSE</option>
                <option value="IT">IT</option>
                <option value="ECE">ECE</option>
                <option value="ME">ME</option>
              </select>
            </div>
            <div className="form-group">
              <label>Academic Year</label>
              <input
                type="text"
                value={year}
                onChange={(e) => setYear(e.target.value)}
                placeholder="2026"
                required
              />
            </div>
          </div>

          <button
            type="submit"
            className="btn-primary"
            style={{ marginTop: 8 }}
            disabled={uploading}
          >
            {uploading ? 'Extracting & Indexing...' : 'Upload & Process PDF'}
          </button>
        </form>
      </div>

      {/* Document Records Table */}
      <div className="admin-card">
        <h3>Managed Documents & Processing Status</h3>
        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Document Name</th>
                <th>Category</th>
                <th>Dept</th>
                <th>Year</th>
                <th>Pages</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {documents.length === 0 ? (
                <tr>
                  <td colSpan="7" style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                    No documents uploaded yet.
                  </td>
                </tr>
              ) : (
                documents.map((d) => (
                  <tr key={d.id}>
                    <td style={{ fontWeight: 500 }}>📄 {d.filename}</td>
                    <td>{d.category}</td>
                    <td>{d.department}</td>
                    <td>{d.year}</td>
                    <td>{d.page_count}</td>
                    <td>
                      <span className={`status-badge status-${d.status}`}>
                        {d.status}
                      </span>
                    </td>
                    <td style={{ display: 'flex', gap: 6 }}>
                      <a
                        href={apiUrl(`/uploads/${encodeURIComponent(d.filename)}`)}
                        target="_blank"
                        rel="noreferrer"
                        className="btn-secondary"
                        style={{ textDecoration: 'none', padding: '4px 8px', fontSize: '0.75rem', display: 'inline-block' }}
                      >
                        View PDF ↗
                      </a>
                      <button
                        className="btn-danger"
                        onClick={() => handleDelete(d.id)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
