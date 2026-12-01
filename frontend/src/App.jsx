import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bot,
  CircleAlert,
  CheckCircle2,
  ChevronRight,
  Eye,
  FileText,
  Files,
  History,
  LoaderCircle,
  LogIn,
  LogOut,
  MessageCircle,
  Send,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Upload,
  UserRound,
  X,
} from 'lucide-react';

const sampleQuestions = [
  'What are the password requirements?',
  'How many days of leave do employees get?',
  'What is the remote work policy?',
];

const defaultRole = 'employee';

function App() {
  const [question, setQuestion] = useState('');
  const [role, setRole] = useState(defaultRole);
  const [accountRole, setAccountRole] = useState('user');
  const [activePage, setActivePage] = useState('assistant');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState([]);
  const [feedbackData, setFeedbackData] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [uploadFile, setUploadFile] = useState(null);
  const [pendingConfirmation, setPendingConfirmation] = useState(null);
  const [toasts, setToasts] = useState([]);
  const [previewDocument, setPreviewDocument] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState('');
  const chatScrollRef = useRef(null);
  const confirmationDialogRef = useRef(null);
  const previewDialogRef = useRef(null);
  const toastTimersRef = useRef(new Map());

  const apiBase = useMemo(() => import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000', []);

  const showToast = (message) => {
    const id = Date.now() + Math.random();
    setToasts((current) => [...current, { id, message }]);
    const timer = window.setTimeout(() => {
      setToasts((current) => current.filter((toast) => toast.id !== id));
      toastTimersRef.current.delete(id);
    }, 4000);
    toastTimersRef.current.set(id, timer);
  };

  const dismissToast = (id) => {
    const timer = toastTimersRef.current.get(id);
    if (timer) window.clearTimeout(timer);
    toastTimersRef.current.delete(id);
    setToasts((current) => current.filter((toast) => toast.id !== id));
  };

  const fetchJson = async (url, options = {}) => {
    const response = await fetch(`${apiBase}${url}`, {
      credentials: 'include',
      ...options,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload?.detail || 'Request failed.');
    }
    return payload;
  };

  const refreshHistory = async () => {
    if (!isAuthenticated) return;
    try {
      const data = await fetchJson(`/history?role=${accountRole}`);
      setHistory(data);
    } catch (err) {
      setError(err.message || 'Could not load history.');
    }
  };

  const refreshFeedback = async () => {
    if (!isAuthenticated) return;
    try {
      const data = await fetchJson(`/feedback-summary?role=${accountRole}`);
      setFeedbackData(data);
    } catch (err) {
      setError(err.message || 'Could not load feedback summary.');
    }
  };

  const refreshDocuments = async () => {
    if (!isAuthenticated || accountRole !== 'admin') return;
    try {
      const data = await fetchJson('/documents');
      setDocuments(data);
    } catch (err) {
      setError(err.message || 'Could not load documents.');
    }
  };

  useEffect(() => {
    const checkSession = async () => {
      try {
        const session = await fetchJson('/session');
        if (session?.role) {
          setAccountRole(session.role);
          setIsAuthenticated(true);
        }
      } catch {
        setIsAuthenticated(false);
      }
    };
    checkSession();
  }, [apiBase]);

  useEffect(() => {
    if (!isAuthenticated) return;
    refreshHistory();
    refreshFeedback();
    refreshDocuments();
  }, [isAuthenticated, accountRole]);

  useEffect(() => {
    if (activePage !== 'assistant' || !chatScrollRef.current) return;
    chatScrollRef.current.scrollTo({
      top: chatScrollRef.current.scrollHeight,
      behavior: 'smooth',
    });
  }, [activePage, loading, messages]);

  useEffect(() => {
    const dialog = confirmationDialogRef.current;
    if (!dialog) return;
    if (pendingConfirmation && !dialog.open) dialog.showModal();
    if (!pendingConfirmation && dialog.open) dialog.close();
  }, [pendingConfirmation]);

  useEffect(() => {
    const dialog = previewDialogRef.current;
    if (!dialog) return;
    if (previewDocument && !dialog.open) dialog.showModal();
    if (!previewDocument && dialog.open) dialog.close();
  }, [previewDocument]);

  useEffect(() => () => {
    toastTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    toastTimersRef.current.clear();
  }, []);

  const handleLogin = async () => {
    setLoading(true);
    setError('');

    try {
      const payload = await fetchJson('/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      });

      setAccountRole(payload.role);
      setIsAuthenticated(true);
      setUsername('');
      setPassword('');
      setActivePage('assistant');
    } catch (err) {
      setError(err.message || 'Unable to sign in.');
      setIsAuthenticated(false);
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = async () => {
    try {
      await fetchJson('/logout', { method: 'POST' });
    } finally {
      setIsAuthenticated(false);
      setAccountRole('user');
      setMessages([]);
      setHistory([]);
      setFeedbackData(null);
      setDocuments([]);
      setActivePage('assistant');
    }
  };

  const askQuestion = async (nextQuestion) => {
    const trimmed = (nextQuestion || question).trim();
    if (!trimmed) return;

    const userMessage = { id: Date.now(), role: 'user', text: trimmed };
    setMessages((current) => [...current, userMessage]);
    setQuestion('');
    setLoading(true);
    setError('');

    try {
      const payload = await fetchJson('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: trimmed,
          top_k: 4,
          user_role: role,
        }),
      });

      setMessages((current) => [
        ...current,
        {
          id: Date.now() + 1,
          role: 'assistant',
          answer: payload.answer,
          action_plan: payload.action_plan || { next_steps: [] },
          sources: payload.sources || [],
        },
      ]);
      await refreshHistory();
    } catch (err) {
      setError(err.message || 'Something went wrong.');
    } finally {
      setLoading(false);
    }
  };

  const saveFeedback = async (conversationId, rating, reason = null) => {
    try {
      await fetchJson('/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversation_id: conversationId,
          role: accountRole,
          rating,
          reason,
        }),
      });
      await refreshHistory();
      await refreshFeedback();
      showToast('Your feedback was saved.');
    } catch (err) {
      setError(err.message || 'Could not save feedback.');
    }
  };

  const uploadDocument = async () => {
    if (!uploadFile) return;
    try {
      const form = new FormData();
      form.append('file', uploadFile);
      const response = await fetch(`${apiBase}/documents/upload`, {
        method: 'POST',
        credentials: 'include',
        body: form,
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload?.detail || 'Could not upload document.');
      }
      const payload = await response.json().catch(() => ({}));
      setUploadFile(null);
      await refreshDocuments();
      showToast(`${payload.filename || uploadFile.name} uploaded.`);
    } catch (err) {
      setError(err.message || 'Could not upload document.');
    }
  };

  const deleteDocument = async (filename) => {
    try {
      await fetchJson(`/documents/${encodeURIComponent(filename)}`, {
        method: 'DELETE',
      });
      await refreshDocuments();
      showToast(`${filename} deleted.`);
    } catch (err) {
      setError(err.message || 'Could not delete document.');
    }
  };

  const openDocumentPreview = async (filename) => {
    setPreviewError('');
    setPreviewLoading(true);
    setPreviewDocument({ filename });
    try {
      const preview = await fetchJson(`/documents/${encodeURIComponent(filename)}/preview`);
      setPreviewDocument(preview);
    } catch (err) {
      setPreviewError(err.message || 'Could not preview this document.');
    } finally {
      setPreviewLoading(false);
    }
  };

  const closeDocumentPreview = () => {
    setPreviewDocument(null);
    setPreviewError('');
  };

  const confirmPendingAction = async () => {
    const action = pendingConfirmation;
    setPendingConfirmation(null);
    if (action) await action.onConfirm();
  };

  const renderAssistantPage = () => (
    <div className="page-section">
      <header className="page-header">
        <div>
          <p className="eyebrow">Knowledge Assistant</p>
          <h1>Policy questions and action guidance</h1>
        </div>
      </header>

      <div className="chat-workspace">
        <div className="chat-transcript" ref={chatScrollRef} role="log" aria-live="polite" aria-label="Conversation">
          {messages.length === 0 && !loading && (
            <div className="chat-empty-state">
              <div className="assistant-avatar large" aria-hidden="true"><Bot size={22} strokeWidth={1.8} /></div>
              <h2>What do you need to know?</h2>
              <p>Choose a question below or ask in your own words.</p>
            </div>
          )}

          {messages.map((message) => (
            <article key={message.id} className={`chat-message ${message.role}`}>
              <div className="chat-speaker">
                <span className={`assistant-avatar ${message.role}`} aria-hidden="true">
                  {message.role === 'user' ? 'You' : 'CK'}
                </span>
                <strong>{message.role === 'user' ? 'You' : 'Company assistant'}</strong>
              </div>
              <div className="message-bubble">
                {message.role === 'user' ? (
                  <p>{message.text}</p>
                ) : (
                  <>
                    <p>{message.answer}</p>

                    {message.action_plan?.next_steps?.length > 0 && (
                      <div className="action-plan">
                        <strong>Recommended next steps</strong>
                        <ol>
                          {message.action_plan.next_steps.map((step, index) => (
                            <li key={`${message.id}-step-${index}`}>{step}</li>
                          ))}
                        </ol>
                      </div>
                    )}

                    {message.sources?.length > 0 && (
                      <div className="sources">
                        <strong>Sources</strong>
                        {message.sources.map((source, index) => (
                          <div key={`${message.id}-source-${index}`} className="source-item">
                            <span>{source.source}</span>
                            {source.page != null && <span>Page {source.page}</span>}
                            <p>{source.text}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            </article>
          ))}

          {loading && (
            <div className="chat-message assistant" role="status">
              <div className="chat-speaker">
                <span className="assistant-avatar assistant" aria-hidden="true">CK</span>
                <strong>Company assistant</strong>
              </div>
              <div className="typing-indicator"><span /><span /><span /><em>Preparing an answer</em></div>
            </div>
          )}
        </div>

        <div className="chat-footer">
          <div className="sample-list-inline" aria-label="Suggested questions">
            {sampleQuestions.map((sample) => (
              <button key={sample} className="sample-button" onClick={() => setQuestion(sample)}>
                {sample}
              </button>
            ))}
          </div>

          <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); askQuestion(question); }}>
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  askQuestion(question);
                }
              }}
              placeholder="Ask about a policy, benefits, HR process, or IT access requirement..."
              rows={2}
              aria-label="Your question"
            />
            <button className="primary-button send-button" type="submit" disabled={loading || !question.trim()}>
              <Send size={15} strokeWidth={1.9} aria-hidden="true" />
              {loading ? 'Thinking...' : 'Send'}
            </button>
          </form>
          <div className="chat-footer-note">Answering as {role}</div>
        </div>
      </div>
    </div>
  );

  const renderHistoryPage = () => (
    <div className="page-section">
      <header className="page-header">
        <div>
          <p className="eyebrow">Conversation history</p>
          <h2>Saved questions and answers</h2>
        </div>
      </header>

      {history.length === 0 ? (
        <div className="empty-card">No saved conversations yet.</div>
      ) : (
        <div className="stack-list">
          {history.map((entry) => (
            <div className="content-card" key={entry.id}>
              <div className="card-header-row">
                <strong>{entry.question}</strong>
                <span className="pill">{entry.feedback === 1 ? 'Helpful' : entry.feedback === 0 ? 'Not helpful' : 'Not rated'}</span>
              </div>
              <p>{entry.answer}</p>
              <div className="feedback-row">
                <button className="mini-button" onClick={() => saveFeedback(entry.id, 1)}><ThumbsUp size={14} aria-hidden="true" /> Helpful</button>
                <button className="mini-button secondary" onClick={() => saveFeedback(entry.id, 0, 'Unclear')}><ThumbsDown size={14} aria-hidden="true" /> Not helpful</button>
              </div>
              {entry.sources?.length > 0 && (
                <div className="tiny-sources">
                  {entry.sources.map((source, index) => (
                    <div key={`${entry.id}-source-${index}`} className="source-item compact">
                      <span>{source.source}</span>
                      {source.page != null && <span>Page {source.page}</span>}
                      <p>{source.text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );

  const renderFeedbackPage = () => {
    if (!feedbackData) {
      return <div className="empty-card">Loading feedback summary...</div>;
    }

    const summary = feedbackData.summary || {};
    const gapSummary = feedbackData.gap_summary || {};

    return (
      <div className="page-section">
        <header className="page-header">
          <div>
            <p className="eyebrow">Employee feedback</p>
            <h2>Quality and review insights</h2>
          </div>
        </header>

        <div className="metrics-grid">
          <div className="metric-card"><span><MessageCircle size={15} aria-hidden="true" /> Total questions</span><strong>{summary.total_responses || 0}</strong></div>
          <div className="metric-card"><span><CheckCircle2 size={15} aria-hidden="true" /> Rated answers</span><strong>{summary.rated_responses || 0}</strong></div>
          <div className="metric-card"><span><ThumbsUp size={15} aria-hidden="true" /> Helpful</span><strong>{summary.helpful_responses || 0}</strong></div>
          <div className="metric-card"><span><CircleAlert size={15} aria-hidden="true" /> Needs review</span><strong>{summary.unhelpful_entries?.length || 0}</strong></div>
        </div>

        <div className="stack-list">
          {(gapSummary.hotspots || []).slice(0, 5).map((item, index) => (
            <div className="content-card" key={`${item.topic}-${index}`}>
              <div className="card-header-row">
                <strong>{item.topic}</strong>
                <span className="pill">{item.count} flagged</span>
              </div>
              <p><strong>Top issue:</strong> {item.most_common_reason}</p>
            </div>
          ))}
        </div>
      </div>
    );
  };

  const renderDocumentsPage = () => (
    <div className="page-section">
      <header className="page-header">
        <div>
          <p className="eyebrow">Documents</p>
          <h2>Knowledge library management</h2>
        </div>
      </header>

      <div className="upload-box">
        <input
          type="file"
          onChange={(e) => {
            setUploadFile(e.target.files?.[0] || null);
          }}
        />
        <button className="primary-button" onClick={uploadDocument} disabled={!uploadFile}><Upload size={16} aria-hidden="true" /> Upload file</button>
      </div>

      <div className="stack-list">
        {documents.length === 0 ? (
          <div className="empty-card">No documents uploaded.</div>
        ) : (
          documents.map((doc) => (
            <div className="content-card" key={doc.filename}>
              <div className="card-header-row">
                <strong>{doc.filename}</strong>
                <div className="document-actions">
                  <button className="mini-button secondary" onClick={() => openDocumentPreview(doc.filename)}>
                    <Eye size={14} aria-hidden="true" /> Preview
                  </button>
                  <button
                    className="mini-button secondary"
                    onClick={() => setPendingConfirmation({
                      title: 'Delete this document?',
                      message: `This will permanently remove ${doc.filename} from the knowledge library.`,
                      confirmLabel: 'Delete document',
                      onConfirm: () => deleteDocument(doc.filename),
                    })}
                  >
                    <Trash2 size={14} aria-hidden="true" /> Delete
                  </button>
                </div>
              </div>
              <p>Type: {doc.file_type || 'TXT'}</p>
              <p>Size: {doc.size_bytes} bytes</p>
              <p>Modified: {doc.modified_at}</p>
            </div>
          ))
        )}
      </div>
    </div>
  );

  if (!isAuthenticated) {
    return (
      <div className="login-shell">
        <div className="login-card">
          <div className="brand">
            <div className="brand-mark">AI</div>
            <div>
              <div className="brand-name">Company Knowledge</div>
              <div className="brand-subtitle">Secure session sign-in</div>
            </div>
          </div>

          <form className="login-form" onSubmit={(event) => { event.preventDefault(); handleLogin(); }}>
          <label className="field-label" htmlFor="login-username">Username</label>
          <input
            id="login-username"
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="Enter your username"
            autoComplete="username"
            required
          />

          <label className="field-label" htmlFor="login-password">Password</label>
          <input
            id="login-password"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Enter your password"
            autoComplete="current-password"
            required
          />

          <button className="primary-button login-submit" type="submit" disabled={loading}>
            <LogIn size={16} aria-hidden="true" />
            {loading ? 'Signing in...' : 'Sign in'}
          </button>
          </form>

          {error && <div className="error-box">{error}</div>}
        </div>
      </div>
    );
  }

  const pages = [
    { key: 'assistant', label: 'Assistant', icon: MessageCircle },
    { key: 'history', label: 'History', icon: History },
    { key: 'feedback', label: 'Feedback', icon: ThumbsUp },
    ...(accountRole === 'admin' ? [{ key: 'documents', label: 'Documents', icon: Files }] : []),
  ];
  const activePageLabel = pages.find((page) => page.key === activePage)?.label || 'Assistant';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-main">
          <div className="brand">
            <div className="brand-mark">CK</div>
            <div>
              <div className="brand-name">Company Knowledge</div>
              <div className="brand-subtitle">Policy workspace</div>
            </div>
          </div>

          <p className="nav-caption">WORKSPACE</p>
          <nav className="nav-list" aria-label="Main navigation">
            {pages.map((page) => {
              const PageIcon = page.icon;
              return (
              <button
                key={page.key}
                className={`nav-button ${activePage === page.key ? 'active' : ''}`}
                onClick={() => setActivePage(page.key)}
                aria-current={activePage === page.key ? 'page' : undefined}
              >
                <PageIcon size={17} strokeWidth={1.8} aria-hidden="true" />
                <span>{page.label}</span>
                {activePage === page.key && <ChevronRight className="nav-arrow" size={15} aria-hidden="true" />}
              </button>
              );
            })}
          </nav>

          <div className="sidebar-block">
            <label className="field-label" htmlFor="audience-role">Answer perspective</label>
            <select id="audience-role" value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="employee">Employee</option>
              <option value="manager">Manager</option>
              <option value="hr">HR</option>
              <option value="it">IT</option>
            </select>
          </div>
        </div>

        <div className="sidebar-account">
          <div className="account-avatar">{accountRole === 'admin' ? 'A' : 'U'}</div>
          <div className="account-copy">
            <strong>{accountRole === 'admin' ? 'Administrator' : 'Team member'}</strong>
            <span>{accountRole === 'admin' ? 'Admin access' : 'Member access'}</span>
          </div>
          <button className="signout-button" onClick={handleLogout}><LogOut size={15} aria-hidden="true" /> Sign out</button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="workspace-topbar">
          <div className="breadcrumb" aria-label={`Current page: ${activePageLabel}`}>
            <span>Workspace</span>
            <ChevronRight className="breadcrumb-divider" size={14} aria-hidden="true" />
            <strong>{activePageLabel}</strong>
          </div>
          <div className="header-actions">
            <div className="session-indicator"><CheckCircle2 className="session-icon" size={15} aria-hidden="true" /> Session active</div>
            <div className="header-account">
              <span className="header-avatar" aria-hidden="true"><UserRound size={15} /></span>
              <span className="header-account-copy">
                <strong>{accountRole === 'admin' ? 'Administrator' : 'Team member'}</strong>
                <span>{accountRole === 'admin' ? 'Admin access' : 'Member access'}</span>
              </span>
            </div>
          </div>
        </header>
        {error && (
          <div className="error-box" role="alert">
            <span>{error}</span>
            <button className="error-dismiss" onClick={() => setError('')} aria-label="Dismiss error"><X size={16} aria-hidden="true" /></button>
          </div>
        )}
        {toasts.length > 0 && (
          <div className="toast-stack" aria-live="polite" aria-relevant="additions">
            {toasts.map((toast) => (
              <div className="toast-message" role="status" key={toast.id}>
                <CheckCircle2 size={17} aria-hidden="true" />
                <span>{toast.message}</span>
                <button onClick={() => dismissToast(toast.id)} aria-label="Dismiss notification">
                  <X size={15} aria-hidden="true" />
                </button>
              </div>
            ))}
          </div>
        )}
        {activePage === 'assistant' && renderAssistantPage()}
        {activePage === 'history' && renderHistoryPage()}
        {activePage === 'feedback' && renderFeedbackPage()}
        {activePage === 'documents' && renderDocumentsPage()}
        <dialog
          ref={confirmationDialogRef}
          className="confirm-dialog"
          aria-labelledby="confirmation-title"
          aria-describedby="confirmation-description"
          onCancel={(event) => {
            event.preventDefault();
            setPendingConfirmation(null);
          }}
          onClick={(event) => {
            if (event.target === event.currentTarget) setPendingConfirmation(null);
          }}
        >
          {pendingConfirmation && (
            <div className="confirm-dialog-content">
              <div className="confirm-dialog-icon"><Trash2 size={19} aria-hidden="true" /></div>
              <h2 id="confirmation-title">{pendingConfirmation.title}</h2>
              <p id="confirmation-description">{pendingConfirmation.message}</p>
              <div className="confirm-dialog-actions">
                <button className="confirm-cancel" autoFocus onClick={() => setPendingConfirmation(null)}>Cancel</button>
                <button className="confirm-delete" onClick={confirmPendingAction}>{pendingConfirmation.confirmLabel}</button>
              </div>
            </div>
          )}
        </dialog>
        <dialog
          ref={previewDialogRef}
          className="document-preview-dialog"
          aria-labelledby="document-preview-title"
          onCancel={(event) => {
            event.preventDefault();
            closeDocumentPreview();
          }}
          onClick={(event) => {
            if (event.target === event.currentTarget) closeDocumentPreview();
          }}
        >
          {previewDocument && (
            <div className="document-preview-content">
              <header className="document-preview-header">
                <div className="document-preview-title-group">
                  <span className="document-preview-file-icon"><FileText size={18} aria-hidden="true" /></span>
                  <div>
                    <p className="eyebrow">{previewDocument.file_type || 'Document preview'}</p>
                    <h2 id="document-preview-title">{previewDocument.filename}</h2>
                  </div>
                </div>
                <button className="document-preview-close" onClick={closeDocumentPreview} aria-label="Close preview">
                  <X size={18} aria-hidden="true" />
                </button>
              </header>
              <div className="document-preview-body">
                {previewLoading && (
                  <div className="document-preview-state" role="status">
                    <LoaderCircle className="preview-spinner" size={19} aria-hidden="true" /> Loading preview...
                  </div>
                )}
                {previewError && <div className="document-preview-error" role="alert">{previewError}</div>}
                {!previewLoading && !previewError && previewDocument.pages?.length > 0 && (
                  <div className="document-preview-pages">
                    {previewDocument.pages.map((page) => (
                      <section className="document-preview-page" key={page.page}>
                        <h3>Page {page.page}</h3>
                        <pre>{page.text}</pre>
                      </section>
                    ))}
                  </div>
                )}
                {!previewLoading && !previewError && !previewDocument.pages?.length && (
                  <pre className="document-preview-text">
                    {previewDocument.content || 'No readable text was found in this document.'}
                  </pre>
                )}
              </div>
            </div>
          )}
        </dialog>
      </main>
    </div>
  );
}

export default App;
