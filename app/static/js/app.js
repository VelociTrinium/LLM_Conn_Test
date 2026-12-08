/**
 * Application Controller & UI State Management
 */

const PRESETS = {
  openai: {
    name: 'OpenAI GPT-4o Mini',
    provider: 'openai',
    baseUrl: 'https://api.openai.com/v1',
    model: 'gpt-4o-mini',
    placeholderKey: 'sk-proj-...'
  },
  anthropic: {
    name: 'Anthropic Claude 3.5 Sonnet',
    provider: 'anthropic',
    baseUrl: 'https://api.anthropic.com',
    model: 'claude-3-5-sonnet-20241022',
    placeholderKey: 'sk-ant-...'
  },
  gemini: {
    name: 'Google Gemini 2.5 Flash',
    provider: 'gemini',
    baseUrl: 'https://generativelanguage.googleapis.com',
    model: 'gemini-2.5-flash',
    placeholderKey: 'AIzaSy...'
  },
  ollama: {
    name: 'Ollama Local (Llama 3.2)',
    provider: 'ollama',
    baseUrl: 'http://localhost:11434/v1',
    model: 'llama3.2',
    placeholderKey: '(No key needed for local Ollama)'
  },
  vllm: {
    name: 'vLLM Local Server',
    provider: 'vllm',
    baseUrl: 'http://localhost:8000/v1',
    model: 'mistralai/Mistral-7B-Instruct-v0.3',
    placeholderKey: '(Usually empty or bearer token)'
  },
  custom: {
    name: 'Custom Endpoint',
    provider: 'custom',
    baseUrl: 'https://api.groq.com/openai/v1',
    model: 'llama-3.1-70b-versatile',
    placeholderKey: 'API Key'
  }
};

const PROMPT_TEMPLATES = {
  ping: "Ping! Reply with 1 short greeting and specify your exact model identifier.",
  code: "Write a high-performance, idiomatic Fibonacci function in Rust with brief comments on space/time complexity.",
  reasoning: "A farmer needs to cross a river with a fox, a goose, and a bag of grain. The boat can only hold the farmer and one item at a time. If left alone together, the fox eats the goose, or the goose eats the grain. Provide the step-by-step solution with strict logical deduction.",
  creative: "Write a captivating 2-paragraph opening for a hard sci-fi novel about humanity's first direct contact with an ancient megastructure orbiting a dead pulsar.",
  json: "Extract the details from this press release into a clean, strictly formatted JSON object with keys: 'company', 'product', 'announcement_date', 'price_usd', 'specs':\n'San Francisco — NeuralFlow Corp unveiled their HyperChip 9 today, Oct 24, priced at $2,499 with 128GB unified memory.'"
};

document.addEventListener('DOMContentLoaded', () => {
  // Initialize UI components
  initTabs();
  initSidebarConnections();
  initModal();
  initChatInputs();
  initPromptTemplates();
  initParameters();

  // Subscribe to connection updates
  window.connectionManager.subscribe(() => {
    renderSidebarConnections();
    renderActiveHeader();
    window.chatController.renderArenaGrid();
  });

  // Initial render
  renderSidebarConnections();
  renderActiveHeader();
  window.chatController.selectAllArenaModels();
  if (window.benchmarkController) {
    window.benchmarkController.init();
  }
  lucide.createIcons();
});

// --- Tab Switching ---
function initTabs() {
  const tabs = [
    { btn: document.getElementById('tab-single-btn'), view: document.getElementById('view-single-chat'), onShow: () => window.chatController.renderSingleChatMessages() },
    { btn: document.getElementById('tab-arena-btn'), view: document.getElementById('view-arena'), onShow: () => window.chatController.renderArenaGrid() },
    { btn: document.getElementById('tab-benchmark-btn'), view: document.getElementById('view-benchmark'), onShow: () => window.benchmarkController && window.benchmarkController.onTabActivated() },
  ].filter(t => t.btn && t.view);

  function activateTab(targetBtn) {
    tabs.forEach(({ btn, view, onShow }) => {
      const isSelected = btn === targetBtn;
      btn.setAttribute('aria-selected', isSelected ? 'true' : 'false');
      if (isSelected) {
        btn.classList.add('bg-slate-700', 'text-cyan-400', 'shadow');
        btn.classList.remove('text-slate-400');
        view.classList.remove('hidden');
        if (onShow) onShow();
      } else {
        btn.classList.remove('bg-slate-700', 'text-cyan-400', 'shadow');
        btn.classList.add('text-slate-400');
        view.classList.add('hidden');
      }
    });
    lucide.createIcons();
  }

  tabs.forEach(({ btn }) => {
    btn.addEventListener('click', () => activateTab(btn));
  });
}

// --- Sidebar Connections List ---
function initSidebarConnections() {
  const addBtn = document.getElementById('add-connection-btn');
  if (addBtn) {
    addBtn.addEventListener('click', () => openModalForCreate());
  }
}

function renderSidebarConnections() {
  const listContainer = document.getElementById('sidebar-connections-list');
  if (!listContainer) return;

  const connections = window.connectionManager.connections;
  const activeId = window.connectionManager.activeId;

  if (connections.length === 0) {
    listContainer.innerHTML = `
      <div class="text-xs text-slate-500 py-6 text-center italic">
        No connections added yet. Click "+ Add" to create one.
      </div>
    `;
    return;
  }

  listContainer.innerHTML = connections.map(conn => {
    const isActive = conn.id === activeId;
    let statusDotColor = 'bg-slate-500';
    if (conn.lastStatus === 'testing') statusDotColor = 'bg-amber-400 animate-ping';
    else if (conn.lastStatus === 'success') statusDotColor = 'bg-emerald-400 shadow-sm shadow-emerald-500/50';
    else if (conn.lastStatus === 'error') statusDotColor = 'bg-rose-500 shadow-sm shadow-rose-500/50';

    const safeId = LLMUI.safeId(conn.id);
    const modelBadge = conn.modelCount
      ? `<span class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">${conn.modelCount} models</span>`
      : '';

    return `
      <div class="group flex items-center justify-between p-2.5 rounded-xl transition-all cursor-pointer border ${isActive
        ? 'bg-slate-800/90 border-cyan-500/50 text-slate-100 shadow-sm'
        : 'bg-slate-850/40 border-slate-800 text-slate-300 hover:bg-slate-800/50 hover:border-slate-700'
      }" onclick="selectConnection('${safeId}')">
        <div class="flex items-center gap-2.5 overflow-hidden flex-1">
          <span class="w-2.5 h-2.5 rounded-full shrink-0 ${statusDotColor}"></span>
          <div class="truncate">
            <div class="text-xs font-semibold truncate ${isActive ? 'text-cyan-300' : 'text-slate-200'}">${LLMUI.escapeHtml(conn.name)}</div>
            <div class="text-[10px] text-slate-400 font-mono truncate flex items-center gap-1.5">
              <span class="truncate">${LLMUI.escapeHtml(conn.model)}</span>
              ${modelBadge}
            </div>
          </div>
        </div>

        <div class="flex items-center gap-1 opacity-80 group-hover:opacity-100">
          <button title="Ping Test" onclick="event.stopPropagation(); window.testSingleConnection('${safeId}')"
            class="p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-cyan-300 transition-colors">
            <i data-lucide="activity" class="w-3.5 h-3.5"></i>
          </button>
          <button title="Edit" onclick="event.stopPropagation(); openModalForEdit('${safeId}')"
            class="p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-slate-200 transition-colors">
            <i data-lucide="settings" class="w-3.5 h-3.5"></i>
          </button>
        </div>
      </div>
    `;
  }).join('');

  lucide.createIcons();
}

function selectConnection(id) {
  window.connectionManager.setActiveConnection(id);
}

function renderActiveHeader() {
  const activeConn = window.connectionManager.getActiveConnection();
  const headerTitle = document.getElementById('header-active-model-name');
  const headerMeta = document.getElementById('header-active-model-meta');
  const headerStatusPill = document.getElementById('header-active-status-pill');

  if (!activeConn) {
    if (headerTitle) headerTitle.textContent = 'No Model Selected';
    if (headerMeta) headerMeta.textContent = 'Configure or select a connection in the sidebar';
    if (headerStatusPill) headerStatusPill.className = 'hidden';
    return;
  }

  if (headerTitle) headerTitle.textContent = activeConn.name;
  if (headerMeta) {
    const provider = activeConn.provider ? ` • ${activeConn.provider}` : '';
    const models = activeConn.modelCount ? ` • ${activeConn.modelCount} models` : '';
    headerMeta.textContent = `${activeConn.model}${provider}${models} • ${activeConn.baseUrl || 'Default URL'}`;
  }

  if (headerStatusPill) {
    headerStatusPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border';
    if (activeConn.lastStatus === 'testing') {
      headerStatusPill.classList.add('bg-amber-950/60', 'text-amber-400', 'border-amber-700/60');
      headerStatusPill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-amber-400 animate-pulse"></span> Testing...`;
    } else if (activeConn.lastStatus === 'success') {
      headerStatusPill.classList.add('bg-emerald-950/60', 'text-emerald-400', 'border-emerald-700/60');
      headerStatusPill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span> Connected (${LLMUI.escapeHtml(activeConn.lastLatency)}ms)`;
    } else if (activeConn.lastStatus === 'error') {
      headerStatusPill.classList.add('bg-rose-950/60', 'text-rose-400', 'border-rose-700/60');
      headerStatusPill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-rose-400"></span> Failed`;
    } else {
      headerStatusPill.classList.add('bg-slate-800', 'text-slate-400', 'border-slate-700');
      headerStatusPill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-slate-500"></span> Untested`;
    }
  }
}

// --- Connection Diagnostics Action ---
window.testSingleConnection = async function (connId) {
  const result = await window.connectionManager.testConnection(connId);
  renderSidebarConnections();
  renderActiveHeader();

  if (!result) {
    showNotification('error', 'Test Ping failed', 'No response received from the backend.');
    return;
  }

  const parts = [];
  if (result.latency_ms !== undefined && result.latency_ms !== null) {
    parts.push(`Latency: ${result.latency_ms}ms`);
  }
  if (result.status_code) parts.push(`HTTP ${result.status_code}`);
  if (result.resolved_url) parts.push(result.resolved_url);
  const detailText = result.details || result.details_text || '';
  if (detailText) parts.push(detailText);

  showNotification(
    result.success ? 'success' : 'error',
    result.message || (result.success ? 'Connection verified.' : 'Connection failed.'),
    parts.join('  •  ')
  );
};

// --- Modal Management (Add / Edit / Test) ---
let editingConnId = null;

function initModal() {
  const modal = document.getElementById('connection-modal');
  const closeBtn = document.getElementById('modal-close-btn');
  const cancelBtn = document.getElementById('modal-cancel-btn');
  const form = document.getElementById('connection-form');
  const testBtn = document.getElementById('modal-test-btn');
  const deleteBtn = document.getElementById('modal-delete-btn');
  const toggleKeyBtn = document.getElementById('toggle-key-visibility-btn');

  closeBtn.addEventListener('click', closeModal);
  cancelBtn.addEventListener('click', closeModal);

  // Toggle API Key visibility
  if (toggleKeyBtn) {
    toggleKeyBtn.addEventListener('click', () => {
      const input = document.getElementById('modal-api-key');
      const isPass = input.type === 'password';
      input.type = isPass ? 'text' : 'password';
      toggleKeyBtn.innerHTML = isPass ? '<i data-lucide="eye-off" class="w-4 h-4"></i>' : '<i data-lucide="eye" class="w-4 h-4"></i>';
      lucide.createIcons();
    });
  }

  // Model Discovery Button
  const discoverBtn = document.getElementById('modal-discover-btn');
  if (discoverBtn) {
    discoverBtn.addEventListener('click', async () => {
      const tempConn = getModalFormData();
      discoverBtn.innerHTML = `<i data-lucide="loader" class="w-3 h-3 animate-spin"></i> Discovering...`;
      discoverBtn.disabled = true;
      lucide.createIcons();

      const panel = document.getElementById('modal-discovery-panel');
      const listEl = document.getElementById('modal-discovery-list');
      const summaryEl = document.getElementById('modal-discovery-summary');
      const msgEl = document.getElementById('modal-discovery-message');

      panel.classList.remove('hidden');
      listEl.innerHTML = `<div class="px-3 py-4 text-[11px] text-slate-400 flex items-center gap-2">
        <i data-lucide="loader" class="w-3.5 h-3.5 animate-spin text-cyan-400"></i> Querying the endpoint for available models...
      </div>`;
      summaryEl.textContent = '';
      msgEl.className = 'hidden';
      lucide.createIcons();

      const data = await window.connectionManager.discoverModels(tempConn);
      renderDiscovery(data);

      discoverBtn.disabled = false;
      discoverBtn.innerHTML = `<i data-lucide="search" class="w-3 h-3"></i> <span>Discover Models</span>`;
      lucide.createIcons();
    });
  }

  // Preset Buttons
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const presetKey = btn.dataset.preset;
      applyPreset(presetKey);
    });
  });

  // Live endpoint analysis while the user edits the form
  const analysisDebounced = LLMUI.debounce(refreshEndpointAnalysis, 300);
  ['modal-provider', 'modal-base-url', 'modal-model'].forEach(id => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('input', analysisDebounced);
      el.addEventListener('change', analysisDebounced);
    }
  });

  // Modal Ping Test Button
  testBtn.addEventListener('click', async () => {
    const tempConn = getModalFormData();
    const resultBox = document.getElementById('modal-test-result');
    testBtn.disabled = true;
    testBtn.innerHTML = `<i data-lucide="loader" class="w-4 h-4 animate-spin"></i> Testing...`;
    lucide.createIcons();

    const res = await window.connectionManager.testConnection(tempConn);

    testBtn.disabled = false;
    testBtn.innerHTML = `<i data-lucide="activity" class="w-4 h-4"></i> Test Ping`;
    lucide.createIcons();

    resultBox.classList.remove('hidden');
    if (res.success) {
      resultBox.className = 'mt-4 p-3 rounded-lg border bg-emerald-950/50 border-emerald-700/60 text-emerald-300 text-xs font-mono';
      resultBox.innerHTML = `
        <div class="font-bold flex items-center gap-1.5 mb-1 text-emerald-400">
          <i data-lucide="check-circle" class="w-4 h-4"></i> ${LLMUI.escapeHtml(res.message)}
        </div>
        <div class="text-[11px] text-emerald-400/80">Round-trip Latency: <b>${LLMUI.escapeHtml(res.latency_ms)}ms</b> • Status: <b>${LLMUI.escapeHtml(res.status_code)}</b></div>
        ${res.resolved_url ? `<div class="text-[11px] text-emerald-400/70 mt-1 break-all">→ ${LLMUI.escapeHtml(res.resolved_url)}</div>` : ''}
      `;
    } else {
      resultBox.className = 'mt-4 p-3 rounded-lg border bg-rose-950/50 border-rose-700/60 text-rose-300 text-xs';
      resultBox.innerHTML = `
        <div class="font-bold flex items-center gap-1.5 mb-1 text-rose-400 font-mono">
          <i data-lucide="x-circle" class="w-4 h-4"></i> ${LLMUI.escapeHtml(res.message)} (HTTP ${LLMUI.escapeHtml(res.status_code || 0)})
        </div>
        <div class="text-[11px] text-rose-300/80 mt-1 whitespace-pre-wrap break-words">${LLMUI.escapeHtml(res.details || res.details_text || 'Check endpoint configuration.')}</div>
        ${res.resolved_url ? `<div class="text-[11px] text-rose-300/60 mt-1 break-all">→ ${LLMUI.escapeHtml(res.resolved_url)}</div>` : ''}
      `;
    }
    lucide.createIcons();
  });

  // Form Submit (Save)
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const data = getModalFormData();
    if (!data.name || !data.model) {
      alert('Please fill out Name and Model.');
      return;
    }
    if (editingConnId) {
      data.id = editingConnId;
    }
    window.connectionManager.upsertConnection(data);
    closeModal();
    showNotification('success', 'Connection Saved', `${data.name} is ready for testing.`);
  });

  // Delete
  if (deleteBtn) {
    deleteBtn.addEventListener('click', () => {
      if (editingConnId && confirm('Delete this connection profile?')) {
        window.connectionManager.deleteConnection(editingConnId);
        closeModal();
      }
    });
  }
}

function openModalForCreate() {
  editingConnId = null;
  document.getElementById('modal-title').textContent = 'Add LLM Connection';
  document.getElementById('modal-delete-btn').classList.add('hidden');
  document.getElementById('modal-test-result').classList.add('hidden');
  document.getElementById('connection-form').reset();
  resetAnalysisPanels();
  applyPreset('openai');
  showModal();
}

function openModalForEdit(id) {
  const conn = window.connectionManager.getConnection(id);
  if (!conn) return;

  editingConnId = id;
  document.getElementById('modal-title').textContent = 'Edit Connection';
  document.getElementById('modal-delete-btn').classList.remove('hidden');
  document.getElementById('modal-test-result').classList.add('hidden');
  resetAnalysisPanels();

  document.getElementById('modal-name').value = conn.name || '';
  document.getElementById('modal-provider').value = conn.provider || 'openai';
  document.getElementById('modal-base-url').value = conn.baseUrl || '';
  document.getElementById('modal-api-key').value = conn.apiKey || '';
  document.getElementById('modal-model').value = conn.model || '';

  showModal();
  refreshEndpointAnalysis();

  // Re-show a previously discovered model list for this connection.
  if (conn.modelCount) {
    showNotification('info', 'Previously discovered',
      `${conn.modelCount} models were available for this connection. Run "Discover Models" to refresh.`);
  }
}

/** Hide the analysis / discovery panels when the modal is reset. */
function resetAnalysisPanels() {
  const info = document.getElementById('modal-connection-info');
  const discovery = document.getElementById('modal-discovery-panel');
  const datalist = document.getElementById('discovered-models-list');
  if (info) info.classList.add('hidden');
  if (discovery) {
    discovery.classList.add('hidden');
    const list = document.getElementById('modal-discovery-list');
    const summary = document.getElementById('modal-discovery-summary');
    const msg = document.getElementById('modal-discovery-message');
    if (list) list.innerHTML = '';
    if (summary) summary.textContent = '';
    if (msg) { msg.className = 'hidden'; msg.innerHTML = ''; }
  }
  if (datalist) datalist.innerHTML = '';
}

function showModal() {
  const modal = document.getElementById('connection-modal');
  modal.classList.remove('hidden');
  lucide.createIcons();
}

function closeModal() {
  const modal = document.getElementById('connection-modal');
  modal.classList.add('hidden');
}

function getModalFormData() {
  return {
    name: document.getElementById('modal-name').value.trim(),
    provider: document.getElementById('modal-provider').value,
    baseUrl: document.getElementById('modal-base-url').value.trim(),
    apiKey: document.getElementById('modal-api-key').value.trim(),
    model: document.getElementById('modal-model').value.trim()
  };
}

function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;

  document.getElementById('modal-name').value = p.name;
  document.getElementById('modal-provider').value = p.provider;
  document.getElementById('modal-base-url').value = p.baseUrl;
  document.getElementById('modal-model').value = p.model;
  document.getElementById('modal-api-key').placeholder = p.placeholderKey;
  refreshEndpointAnalysis();
}

// --- Endpoint Analysis (no network request) ---

// Guards against out-of-order responses: only the newest request may render.
let analysisRequestId = 0;

async function refreshEndpointAnalysis() {
  const form = getModalFormData();
  const panel = document.getElementById('modal-connection-info');
  if (!panel) return;

  const requestId = ++analysisRequestId;

  try {
    const res = await fetch('/api/connection/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        provider: form.provider,
        base_url: form.baseUrl,
        model: form.model
      })
    });
    if (!res.ok) return;
    const info = await res.json();
    // A newer analysis was requested while this one was in flight.
    if (requestId !== analysisRequestId) return;
    renderEndpointAnalysis(info);
  } catch (err) {
    // Endpoint analysis is advisory only - never block the form on failure.
  }
}

function renderEndpointAnalysis(info) {
  const panel = document.getElementById('modal-connection-info');
  const listEl = document.getElementById('modal-info-list');
  const modeEl = document.getElementById('modal-info-provider-mode');
  const modelEl = document.getElementById('modal-model-info');
  if (!panel || !info) return;

  panel.classList.remove('hidden');
  modeEl.textContent = info.provider_mode || '';
  modeEl.className = 'text-[10px] font-mono px-1.5 py-0.5 rounded bg-cyan-950 text-cyan-400 border border-cyan-900';

  const kindLabel = {
    'cloud': 'Hosted cloud API',
    'self-hosted': 'Self-hosted engine',
    'third-party': 'Third-party API'
  }[info.endpoint_kind] || info.endpoint_kind;

  const rows = [
    ['Protocol', info.provider_label],
    ['Target', kindLabel],
    ['Chat endpoint', info.chat_url],
    ['Model list', info.discovery_url],
    ['Auth', info.auth_style]
  ];

  listEl.innerHTML = rows.map(([label, value]) => `
    <div class="flex gap-2">
      <dt class="text-slate-500 w-24 shrink-0">${LLMUI.escapeHtml(label)}</dt>
      <dd class="text-slate-300 break-all min-w-0">${LLMUI.escapeHtml(value || '-')}</dd>
    </div>
  `).join('');

  if (info.model) {
    const m = info.model;
    const badges = (m.capability_labels || []).map(cap => {
      const tone = cap === 'Reasoning'
        ? 'bg-amber-950/60 text-amber-300 border-amber-800/60'
        : cap === 'Vision'
          ? 'bg-violet-950/60 text-violet-300 border-violet-800/60'
          : 'bg-slate-800 text-slate-300 border-slate-700';
      return `<span class="text-[9px] font-mono px-1.5 py-0.5 rounded border ${tone}">${LLMUI.escapeHtml(cap)}</span>`;
    }).join('');

    modelEl.classList.remove('hidden');
    modelEl.innerHTML = `
      <div class="flex items-center gap-2 flex-wrap">
        <span class="font-mono text-cyan-300">${LLMUI.escapeHtml(m.name || m.id)}</span>
        <span class="text-slate-500">family:</span>
        <span class="font-mono text-slate-400">${LLMUI.escapeHtml(m.family || '-')}</span>
        ${badges}
      </div>
      <div class="text-slate-400 leading-snug">${LLMUI.escapeHtml(m.summary || '')}</div>
      ${info.thinking_note ? `<div class="text-slate-500 leading-snug">💭 ${LLMUI.escapeHtml(info.thinking_note)}</div>` : ''}
      ${info.engine_switch ? `<div class="text-slate-500 leading-snug">${LLMUI.escapeHtml(info.engine_switch)}</div>` : ''}
    `;
  } else {
    modelEl.classList.add('hidden');
    modelEl.innerHTML = '';
  }

  lucide.createIcons();
}

// --- Discovered Models Rendering ---

function renderDiscovery(data) {
  const panel = document.getElementById('modal-discovery-panel');
  const listEl = document.getElementById('modal-discovery-list');
  const summaryEl = document.getElementById('modal-discovery-summary');
  const msgEl = document.getElementById('modal-discovery-message');
  const datalist = document.getElementById('discovered-models-list');
  if (!panel) return;

  panel.classList.remove('hidden');

  if (!data || !data.success) {
    summaryEl.textContent = '';
    msgEl.className = 'px-3 py-2 text-[11px] bg-rose-950/40 border-rose-800/50 text-rose-300';
    msgEl.innerHTML = `
      <div class="font-semibold text-rose-400">${LLMUI.escapeHtml(data?.message || 'Model discovery failed.')}</div>
      ${data?.details_text ? `<div class="text-rose-300/70 mt-1">${LLMUI.escapeHtml(data.details_text)}</div>` : ''}
      ${data?.source_url ? `<div class="text-rose-300/50 mt-1 font-mono break-all">→ ${LLMUI.escapeHtml(data.source_url)}</div>` : ''}
    `;
    listEl.innerHTML = '';
    lucide.createIcons();
    return;
  }

  const models = data.details && data.details.length ? data.details : [];
  summaryEl.textContent = data.summary || '';

  msgEl.className = 'hidden';
  msgEl.innerHTML = '';

  if (datalist) {
    datalist.innerHTML = (data.models || []).map(m => `<option value="${LLMUI.escapeHtml(m)}"></option>`).join('');
  }

  if (!models.length) {
    listEl.innerHTML = `<div class="px-3 py-4 text-[11px] text-slate-400">This endpoint reported no models. Enter a model id manually and use 'Test Ping' to verify it.</div>`;
    lucide.createIcons();
    return;
  }

  listEl.innerHTML = models.map(m => {
    const facts = [];
    const meta = m.metadata || {};
    if (meta.owned_by) facts.push(`owner: ${meta.owned_by}`);
    if (meta.display_name && meta.display_name !== m.name) facts.push(meta.display_name);
    if (meta.parameter_size) facts.push(meta.parameter_size);
    if (meta.quantization) facts.push(meta.quantization);
    if (meta.family) facts.push(`family: ${meta.family}`);
    if (meta.size_bytes) facts.push(LLMUI.formatBytes(meta.size_bytes));
    if (meta.input_token_limit) facts.push(`ctx: ${Number(meta.input_token_limit).toLocaleString()} tokens`);
    if (meta.output_token_limit) facts.push(`max out: ${Number(meta.output_token_limit).toLocaleString()} tokens`);
    if (meta.created) facts.push(`added ${LLMUI.formatDate(meta.created)}`);
    if (meta.created_at) facts.push(`added ${String(meta.created_at).slice(0, 10)}`);

    const badges = (m.capability_labels || []).map(cap => {
      const tone = cap === 'Reasoning'
        ? 'bg-amber-950/60 text-amber-300 border-amber-800/60'
        : cap === 'Vision'
          ? 'bg-violet-950/60 text-violet-300 border-violet-800/60'
          : 'bg-slate-800 text-slate-300 border-slate-700';
      return `<span class="text-[9px] font-mono px-1 py-0.5 rounded border ${tone}">${LLMUI.escapeHtml(cap)}</span>`;
    }).join('');

    const modelId = LLMUI.escapeHtml(m.id);
    return `
      <button type="button" class="w-full text-left px-3 py-2 hover:bg-slate-800/60 transition-colors group"
        onclick="applyDiscoveredModel('${LLMUI.escapeHtml(m.id)}')">
        <div class="flex items-center gap-2 flex-wrap">
          <span class="font-mono text-[11px] text-cyan-300 group-hover:text-cyan-200 break-all">${modelId}</span>
          ${badges}
          <span class="ml-auto text-[10px] text-slate-600 group-hover:text-cyan-400 opacity-0 group-hover:opacity-100 transition-opacity">use →</span>
        </div>
        ${facts.length ? `<div class="text-[10px] text-slate-500 font-mono mt-0.5 truncate">${LLMUI.escapeHtml(facts.join(' • '))}</div>` : ''}
      </button>
    `;
  }).join('');

  lucide.createIcons();
}

function applyDiscoveredModel(modelId) {
  const input = document.getElementById('modal-model');
  if (!input) return;
  input.value = modelId;
  refreshEndpointAnalysis();
  showNotification('success', 'Model Selected', modelId);
}

// --- Chat Inputs & Interactions ---
function initChatInputs() {
  const singleInput = document.getElementById('chat-input-textarea');
  const singleSendBtn = document.getElementById('chat-send-btn');
  const singleStopBtn = document.getElementById('chat-stop-btn');
  const clearChatBtn = document.getElementById('clear-chat-btn');
  const testHeaderBtn = document.getElementById('header-test-btn');

  if (singleSendBtn && singleInput) {
    singleSendBtn.addEventListener('click', () => {
      const text = singleInput.value.trim();
      if (text) {
        window.chatController.sendSingleChatMessage(text);
        singleInput.value = '';
      }
    });

    singleInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        singleSendBtn.click();
      }
    });
  }

  if (singleStopBtn) {
    singleStopBtn.addEventListener('click', () => {
      window.chatController.stopSingleChat();
    });
  }

  if (clearChatBtn) {
    clearChatBtn.addEventListener('click', () => {
      window.chatController.clearChatHistory();
    });
  }

  const chatExportBtn = document.getElementById('chat-export-btn');
  if (chatExportBtn) {
    chatExportBtn.addEventListener('click', () => {
      window.chatController.exportSingleChatToMarkdown();
    });
  }

  const arenaExportBtn = document.getElementById('arena-export-btn');
  if (arenaExportBtn) {
    arenaExportBtn.addEventListener('click', () => {
      window.chatController.exportArenaToMarkdown();
    });
  }

  if (testHeaderBtn) {
    testHeaderBtn.addEventListener('click', () => {
      const active = window.connectionManager.getActiveConnection();
      if (active) window.testSingleConnection(active.id);
    });
  }

  // Arena inputs
  const arenaInput = document.getElementById('arena-input-textarea');
  const arenaSendBtn = document.getElementById('arena-send-btn');
  const arenaStopBtn = document.getElementById('arena-stop-btn');

  if (arenaSendBtn && arenaInput) {
    arenaSendBtn.addEventListener('click', () => {
      const text = arenaInput.value.trim();
      if (text) {
        window.chatController.broadcastArenaMessage(text);
        arenaInput.value = '';
      }
    });

    arenaInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        arenaSendBtn.click();
      }
    });
  }

  if (arenaStopBtn) {
    arenaStopBtn.addEventListener('click', () => {
      window.chatController.stopAllArenaStreams();
    });
  }
}

// --- Prompt Templates Library ---
function initPromptTemplates() {
  document.querySelectorAll('.prompt-template-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const templateKey = btn.dataset.template;
      const text = PROMPT_TEMPLATES[templateKey];
      if (!text) return;

      const singleInput = document.getElementById('chat-input-textarea');
      const arenaInput = document.getElementById('arena-input-textarea');
      if (singleInput) singleInput.value = text;
      if (arenaInput) arenaInput.value = text;

      // Pulse feedback
      btn.classList.add('bg-cyan-900', 'border-cyan-500');
      setTimeout(() => btn.classList.remove('bg-cyan-900', 'border-cyan-500'), 400);
    });
  });
}

// --- Parameters Sliders ---
function initParameters() {
  const tempSlider = document.getElementById('param-temperature');
  const tempVal = document.getElementById('val-temperature');
  if (tempSlider && tempVal) {
    tempSlider.addEventListener('input', () => {
      tempVal.textContent = tempSlider.value;
    });
  }

  const tokenSlider = document.getElementById('param-max-tokens');
  const tokenVal = document.getElementById('val-max-tokens');
  if (tokenSlider && tokenVal) {
    tokenSlider.addEventListener('input', () => {
      tokenVal.textContent = tokenSlider.value;
    });
  }

  // Thinking Toggle & Budget
  const thinkingCheckbox = document.getElementById('param-enable-thinking');
  const budgetContainer = document.getElementById('param-thinking-budget-container');
  if (thinkingCheckbox && budgetContainer) {
    thinkingCheckbox.addEventListener('change', () => {
      budgetContainer.classList.toggle('hidden', !thinkingCheckbox.checked);
    });
  }

  const budgetSlider = document.getElementById('param-thinking-budget');
  const budgetVal = document.getElementById('val-thinking-budget');
  if (budgetSlider && budgetVal) {
    budgetSlider.addEventListener('input', () => {
      budgetVal.textContent = `${budgetSlider.value} tokens`;
    });
  }
}

// --- Toast Notifications ---
function showNotification(type, title, subtitle = '') {
  const toast = document.getElementById('toast-notification');
  if (!toast) return;

  const palette = {
    success: {
      shell: 'bg-slate-900/95 border-emerald-500/50 text-emerald-200',
      icon: 'bg-emerald-950 text-emerald-400',
      glyph: 'check'
    },
    error: {
      shell: 'bg-slate-900/95 border-rose-500/50 text-rose-200',
      icon: 'bg-rose-950 text-rose-400',
      glyph: 'alert-triangle'
    },
    info: {
      shell: 'bg-slate-900/95 border-cyan-500/50 text-cyan-200',
      icon: 'bg-cyan-950 text-cyan-400',
      glyph: 'info'
    }
  };
  const tone = palette[type] || palette.info;

  toast.className = `fixed bottom-5 right-5 z-50 flex items-start gap-3 p-4 rounded-xl border shadow-2xl backdrop-blur-md transition-all duration-300 max-w-sm ${tone.shell}`;

  toast.innerHTML = `
    <div class="p-1 rounded-full ${tone.icon}">
      <i data-lucide="${tone.glyph}" class="w-4 h-4"></i>
    </div>
    <div class="flex-1">
      <div class="text-xs font-bold text-slate-100 break-words">${LLMUI.escapeHtml(title)}</div>
      ${subtitle ? `<div class="text-[11px] text-slate-400 mt-0.5 font-mono break-words whitespace-pre-wrap">${LLMUI.escapeHtml(subtitle)}</div>` : ''}
    </div>
  `;

  lucide.createIcons();
  toast.classList.remove('hidden', 'opacity-0');
  toast.classList.add('opacity-100');

  setTimeout(() => {
    toast.classList.add('opacity-0');
    setTimeout(() => toast.classList.add('hidden'), 300);
  }, 5000);
}

