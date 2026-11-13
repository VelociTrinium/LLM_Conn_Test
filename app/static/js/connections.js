/**
 * Connection Management & Health Diagnostics
 * Persists connection configurations in browser localStorage.
 */

const STORAGE_KEY = 'llm_tester_connections_v1';
const ACTIVE_CONN_KEY = 'llm_tester_active_conn_id';

// Default starter templates
const DEFAULT_CONNECTIONS = [
  {
    id: 'conn-openai',
    name: 'OpenAI GPT-4o Mini',
    provider: 'openai',
    baseUrl: 'https://api.openai.com/v1',
    apiKey: '',
    model: 'gpt-4o-mini',
    lastStatus: 'untested', // 'untested' | 'testing' | 'success' | 'error'
    lastLatency: null,
    lastTested: null,
    lastDetails: ''
  },
  {
    id: 'conn-claude',
    name: 'Anthropic Claude 3.5 Sonnet',
    provider: 'anthropic',
    baseUrl: 'https://api.anthropic.com',
    apiKey: '',
    model: 'claude-3-5-sonnet-20241022',
    lastStatus: 'untested',
    lastLatency: null,
    lastTested: null,
    lastDetails: ''
  },
  {
    id: 'conn-gemini',
    name: 'Google Gemini 2.5 Flash',
    provider: 'gemini',
    baseUrl: 'https://generativelanguage.googleapis.com',
    apiKey: '',
    model: 'gemini-2.5-flash',
    lastStatus: 'untested',
    lastLatency: null,
    lastTested: null,
    lastDetails: ''
  },
  {
    id: 'conn-ollama',
    name: 'Ollama Local (Llama 3.2)',
    provider: 'ollama',
    baseUrl: 'http://localhost:11434/v1',
    apiKey: '',
    model: 'llama3.2',
    lastStatus: 'untested',
    lastLatency: null,
    lastTested: null,
    lastDetails: ''
  },
  {
    id: 'conn-vllm',
    name: 'vLLM Local Server',
    provider: 'vllm',
    baseUrl: 'http://localhost:8000/v1',
    apiKey: '',
    model: 'mistralai/Mistral-7B-Instruct-v0.3',
    lastStatus: 'untested',
    lastLatency: null,
    lastTested: null,
    lastDetails: ''
  }
];

class ConnectionManager {
  constructor() {
    // NOTE: `listeners` must exist before anything can call notify().
    // loadConnections() seeds the default list and therefore triggers notify().
    this.listeners = [];
    this.connections = this.loadConnections();
    this.activeId = localStorage.getItem(ACTIVE_CONN_KEY) || (this.connections[0] ? this.connections[0].id : null);
  }

  loadConnections() {
    try {
      const data = localStorage.getItem(STORAGE_KEY);
      if (data) {
        const parsed = JSON.parse(data);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch (e) {
      console.error('Failed to parse saved connections', e);
    }
    // Default initial seed
    this.saveConnections(DEFAULT_CONNECTIONS);
    return JSON.parse(JSON.stringify(DEFAULT_CONNECTIONS));
  }

  saveConnections(list) {
    this.connections = list;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    this.notify();
  }

  getActiveConnection() {
    return this.connections.find(c => c.id === this.activeId) || this.connections[0] || null;
  }

  setActiveConnection(id) {
    this.activeId = id;
    localStorage.setItem(ACTIVE_CONN_KEY, id);
    this.notify();
  }

  getConnection(id) {
    return this.connections.find(c => c.id === id);
  }

  upsertConnection(connData) {
    const existingIndex = this.connections.findIndex(c => c.id === connData.id);
    let updated;
    if (existingIndex >= 0) {
      updated = [...this.connections];
      updated[existingIndex] = { ...updated[existingIndex], ...connData };
    } else {
      const newConn = {
        ...connData,
        id: connData.id || 'conn-' + Date.now(),
        lastStatus: 'untested',
        lastLatency: null,
        lastTested: null
      };
      updated = [...this.connections, newConn];
    }
    this.saveConnections(updated);
    if (!this.activeId && updated.length > 0) {
      this.setActiveConnection(updated[0].id);
    }
    return connData.id;
  }

  deleteConnection(id) {
    const updated = this.connections.filter(c => c.id !== id);
    if (this.activeId === id) {
      this.activeId = updated.length > 0 ? updated[0].id : null;
      localStorage.setItem(ACTIVE_CONN_KEY, this.activeId || '');
    }
    this.saveConnections(updated);
  }

  subscribe(listener) {
    this.listeners.push(listener);
    return () => {
      this.listeners = this.listeners.filter(l => l !== listener);
    };
  }

  notify() {
    this.listeners.forEach(fn => fn(this.connections, this.getActiveConnection()));
  }

  async testConnection(connIdOrObj) {
    const conn = typeof connIdOrObj === 'string' ? this.getConnection(connIdOrObj) : connIdOrObj;
    if (!conn) return { success: false, message: 'Connection profile not found' };

    // Update status to testing
    if (conn.id) {
      this.updateStatus(conn.id, 'testing');
    }

    try {
      const res = await fetch('/api/test-connection', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: conn.provider,
          base_url: conn.baseUrl,
          api_key: conn.apiKey,
          model: conn.model
        })
      });

      const data = await res.json();
      const status = data.success ? 'success' : 'error';

      if (conn.id) {
        this.updateStatus(conn.id, status, data.latency_ms, data.message, data.details, data.status_code);
      }

      return data;
    } catch (err) {
      const errResult = {
        success: false,
        status_code: 500,
        latency_ms: 0,
        message: 'Network error calling backend test endpoint',
        details: err.message
      };
      if (conn.id) {
        this.updateStatus(conn.id, 'error', 0, errResult.message, errResult.details);
      }
      return errResult;
    }
  }

  updateStatus(id, status, latency = null, message = '', details = '', statusCode = null) {
    const idx = this.connections.findIndex(c => c.id === id);
    if (idx >= 0) {
      this.connections[idx].lastStatus = status;
      if (latency !== null) this.connections[idx].lastLatency = latency;
      this.connections[idx].lastTested = new Date().toLocaleTimeString();
      this.connections[idx].lastMessage = message;
      this.connections[idx].lastDetails = details;
      this.connections[idx].lastStatusCode = statusCode;
      this.saveConnections([...this.connections]);
    }
  }

  /**
   * Lists the models this API key / endpoint can reach.
   * The result is cached on the connection so the sidebar can show it.
   */
  async discoverModels(connIdOrObj) {
    const conn = typeof connIdOrObj === 'string' ? this.getConnection(connIdOrObj) : connIdOrObj;
    if (!conn) {
      return {
        success: false,
        count: 0,
        models: [],
        details: [],
        message: 'Connection profile not found.',
        details_text: 'Save the connection before discovering models.'
      };
    }

    try {
      const res = await fetch('/api/models/discover', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: conn.provider,
          base_url: conn.baseUrl,
          api_key: conn.apiKey
        })
      });
      const data = await res.json();
      if (conn.id && data.success) {
        this.updateDiscovery(conn.id, data);
      }
      return data;
    } catch (err) {
      return {
        success: false,
        count: 0,
        models: [],
        details: [],
        message: 'Network error while contacting the backend discovery endpoint.',
        details_text: err.message
      };
    }
  }

  updateDiscovery(id, data) {
    const idx = this.connections.findIndex(c => c.id === id);
    if (idx >= 0) {
      this.connections[idx].modelCount = data.count || 0;
      this.connections[idx].modelSummary = data.summary || '';
      this.connections[idx].lastDiscovery = new Date().toLocaleTimeString();
      this.saveConnections([...this.connections]);
    }
  }
}

// Global instance
window.connectionManager = new ConnectionManager();

