/**
 * Sequential Ollama Benchmark Queue Controller
 * Drives discovery, queue ordering, multi-prompt configuration, live SSE progress,
 * cooldown skip/stop controls, and frontier-ready JSON export.
 */

const BENCHMARK_CODING_PRESETS = {
  intervals:
    'Write a Python function to merge overlapping intervals and explain its time complexity.',
  ratelimit:
    'Implement a thread-safe token-bucket rate limiter in Python with clear type annotations and brief complexity notes.',
  bughunt:
    'Find all bugs and edge-case flaws in this Python LRU cache implementation, explain each issue, and provide a fixed version:\n\n```python\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.cache = {}\n    def get(self, k):\n        if k not in self.cache: return -1\n        v = self.cache[k]\n        return v\n    def put(self, k, v):\n        if len(self.cache) >= self.cap:\n            self.cache.pop(next(iter(self.cache)))\n        self.cache[k] = v\n```',
  jsonparser:
    'Write a Python utility that parses NDJSON server log lines into structured dictionaries, skips malformed lines while counting errors, and computes p95 latency per endpoint.'
};

class BenchmarkController {
  constructor() {
    this.models = []; // Ordered list from Ollama /api/tags
    this.selectedModels = new Set();
    this.prompts = [BENCHMARK_CODING_PRESETS.intervals];
    this.activeJobId = null;
    this.currentFilename = null;
    this.currentDocument = null;
    this.eventSource = null;
    this.isRunning = false;
    this.initialized = false;
  }

  init() {
    if (this.initialized) return;
    this.initialized = true;

    this.bindEvents();
    this.renderPrompts();
    this.loadHistoryList();
    this.checkActiveJob();
  }

  onTabActivated() {
    if (!this.models.length) {
      this.discoverModels();
    }
    this.loadHistoryList();
  }

  bindEvents() {
    const discoverBtn = document.getElementById('bench-discover-btn');
    if (discoverBtn) {
      discoverBtn.addEventListener('click', () => this.discoverModels());
    }

    document.querySelectorAll('.bench-filter-btn').forEach(btn => {
      btn.addEventListener('click', () => this.applyFilter(btn.dataset.benchFilter));
    });

    const addPromptBtn = document.getElementById('bench-add-prompt-btn');
    if (addPromptBtn) {
      addPromptBtn.addEventListener('click', () => {
        this.prompts.push('');
        this.renderPrompts();
      });
    }

    document.querySelectorAll('.bench-preset-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const text = BENCHMARK_CODING_PRESETS[btn.dataset.benchPreset];
        if (!text) return;
        if (this.prompts.length === 1 && !this.prompts[0].trim()) {
          this.prompts[0] = text;
        } else if (!this.prompts.includes(text)) {
          this.prompts.push(text);
        }
        this.renderPrompts();
      });
    });

    const startBtn = document.getElementById('bench-start-btn');
    if (startBtn) startBtn.addEventListener('click', () => this.startQueue());

    const stopBtn = document.getElementById('bench-stop-btn');
    if (stopBtn) stopBtn.addEventListener('click', () => this.controlJob('stop'));

    const skipWaitBtn = document.getElementById('bench-skip-wait-btn');
    if (skipWaitBtn) skipWaitBtn.addEventListener('click', () => this.controlJob('skip-wait'));

    const skipModelBtn = document.getElementById('bench-skip-model-btn');
    if (skipModelBtn) skipModelBtn.addEventListener('click', () => this.controlJob('skip-model'));

    const downloadBtn = document.getElementById('bench-download-json-btn');
    if (downloadBtn) {
      downloadBtn.addEventListener('click', () => this.downloadCurrentJson());
    }

    const historySelect = document.getElementById('bench-history-select');
    if (historySelect) {
      historySelect.addEventListener('change', () => {
        if (historySelect.value) {
          this.loadResultFile(historySelect.value);
        }
      });
    }

    const inspectorClose = document.getElementById('bench-inspector-close');
    if (inspectorClose) {
      inspectorClose.addEventListener('click', () => {
        const panel = document.getElementById('bench-inspector-panel');
        if (panel) panel.classList.add('hidden');
      });
    }
  }

  getBaseUrl() {
    return document.getElementById('bench-base-url')?.value.trim() || 'http://localhost:11434';
  }

  async discoverModels() {
    const btn = document.getElementById('bench-discover-btn');
    const listEl = document.getElementById('bench-models-list');
    const envEl = document.getElementById('bench-env-badge');

    if (btn) {
      btn.disabled = true;
      btn.innerHTML = '<i data-lucide="loader" class="w-3.5 h-3.5 animate-spin"></i><span>Discovering...</span>';
      lucide.createIcons();
    }

    try {
      const res = await fetch('/api/benchmark/discover', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ base_url: this.getBaseUrl() })
      });
      const data = await res.json();

      if (data.environment && envEl) {
        const env = data.environment;
        const gpuNames = (env.gpus || []).map(g => g.name).filter(Boolean).join(', ');
        const poolLabel = env.has_dgpu ? 'Compute: dGPU VRAM' : 'Compute: CPU + System RAM';
        const parts = [];
        if (env.ram_total_gb) parts.push(`${env.ram_total_gb} GB RAM`);
        if (env.cpu_name || env.cpu_processor) parts.push(env.cpu_name || env.cpu_processor);
        if (gpuNames) parts.push(gpuNames);
        parts.push(poolLabel);
        if (env.ollama_version) parts.push(`Ollama ${env.ollama_version}`);
        envEl.textContent = parts.join(' • ') || 'Environment ready';
      }

      if (!data.success) {
        if (listEl) {
          listEl.innerHTML = `<div class="p-4 text-xs text-rose-300 bg-rose-950/30 rounded-xl">${LLMUI.escapeHtml(data.message || 'Discovery failed')}</div>`;
        }
        return;
      }

      const prevSelected = new Set(this.selectedModels);
      this.models = data.models || [];
      if (prevSelected.size === 0) {
        // Default: select all discovered models under 8.5 GB so laptop runs don't OOM unexpectedly,
        // or all if none are <= 8.5 GB.
        const safe = this.models.filter(m => (m.size_gb || 0) <= 8.5);
        const initial = safe.length ? safe : this.models;
        this.selectedModels = new Set(initial.map(m => m.name));
      } else {
        this.selectedModels = new Set(
          this.models.filter(m => prevSelected.has(m.name)).map(m => m.name)
        );
      }

      this.renderModelsList();
    } catch (err) {
      if (listEl) {
        listEl.innerHTML = `<div class="p-4 text-xs text-rose-300">${LLMUI.escapeHtml(err.message)}</div>`;
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = '<i data-lucide="refresh-cw" class="w-3.5 h-3.5"></i><span>Discover Local Models</span>';
        lucide.createIcons();
      }
    }
  }

  applyFilter(mode) {
    if (mode === 'all') {
      this.selectedModels = new Set(this.models.map(m => m.name));
    } else if (mode === 'none') {
      this.selectedModels.clear();
    } else {
      const limit = parseFloat(mode);
      if (Number.isFinite(limit)) {
        this.selectedModels = new Set(
          this.models.filter(m => (m.size_gb || 0) <= limit).map(m => m.name)
        );
      }
    }
    this.renderModelsList();
  }

  moveModel(index, delta) {
    const target = index + delta;
    if (target < 0 || target >= this.models.length) return;
    const copy = [...this.models];
    const [item] = copy.splice(index, 1);
    copy.splice(target, 0, item);
    this.models = copy;
    this.renderModelsList();
  }

  toggleModel(name) {
    if (this.selectedModels.has(name)) {
      this.selectedModels.delete(name);
    } else {
      this.selectedModels.add(name);
    }
    this.updateSelectionSummary();
  }

  updateSelectionSummary() {
    const el = document.getElementById('bench-selection-summary');
    if (!el) return;
    const orderedSelected = this.models.filter(m => this.selectedModels.has(m.name));
    const totalGb = orderedSelected.reduce((acc, m) => acc + (m.size_gb || 0), 0);
    el.textContent = `${orderedSelected.length} / ${this.models.length} models queued (${totalGb.toFixed(1)} GB total weights)`;
  }

  renderModelsList() {
    const listEl = document.getElementById('bench-models-list');
    if (!listEl) return;

    if (!this.models.length) {
      listEl.innerHTML = '<div class="text-xs text-slate-500 py-6 text-center">No models found at Ollama endpoint.</div>';
      this.updateSelectionSummary();
      return;
    }

    listEl.innerHTML = this.models.map((m, idx) => {
      const checked = this.selectedModels.has(m.name) ? 'checked' : '';
      const thinkBadge = m.is_reasoning_model
        ? '<span class="px-1.5 py-0.5 rounded text-[9px] font-mono bg-amber-950/70 text-amber-300 border border-amber-800/60">Thinking</span>'
        : '';
      const visionBadge = m.supports_vision
        ? '<span class="px-1.5 py-0.5 rounded text-[9px] font-mono bg-violet-950/70 text-violet-300 border border-violet-800/60">Vision</span>'
        : '';
      const heavyBadge = (m.size_gb || 0) >= 12
        ? '<span class="px-1.5 py-0.5 rounded text-[9px] font-mono bg-rose-950/70 text-rose-300 border border-rose-800/60">Large</span>'
        : '';

      return `
        <div class="flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg hover:bg-slate-800/50 transition-colors">
          <label class="flex items-center gap-2.5 min-w-0 flex-1 cursor-pointer">
            <input type="checkbox" ${checked} data-model-name="${LLMUI.escapeHtml(m.name)}"
              class="bench-model-checkbox rounded accent-cyan-500 shrink-0">
            <div class="min-w-0 flex-1">
              <div class="flex items-center gap-1.5 flex-wrap">
                <span class="text-xs font-mono font-semibold text-slate-200 truncate">${LLMUI.escapeHtml(m.name)}</span>
                ${thinkBadge}${visionBadge}${heavyBadge}
              </div>
              <div class="text-[10px] font-mono text-slate-400 truncate">
                ${LLMUI.escapeHtml(String(m.size_gb))} GB • ${LLMUI.escapeHtml(m.parameter_size || '?')} • ${LLMUI.escapeHtml(m.quantization_level || '?')}
              </div>
            </div>
          </label>
          <div class="flex items-center gap-1 shrink-0">
            <button type="button" data-move-idx="${idx}" data-move-delta="-1" title="Move up"
              class="bench-move-btn p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-slate-200 disabled:opacity-30" ${idx === 0 ? 'disabled' : ''}>
              <i data-lucide="chevron-up" class="w-3.5 h-3.5"></i>
            </button>
            <button type="button" data-move-idx="${idx}" data-move-delta="1" title="Move down"
              class="bench-move-btn p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-slate-200 disabled:opacity-30" ${idx === this.models.length - 1 ? 'disabled' : ''}>
              <i data-lucide="chevron-down" class="w-3.5 h-3.5"></i>
            </button>
          </div>
        </div>
      `;
    }).join('');

    listEl.querySelectorAll('.bench-model-checkbox').forEach(cb => {
      cb.addEventListener('change', () => this.toggleModel(cb.dataset.modelName));
    });
    listEl.querySelectorAll('.bench-move-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.moveModel(parseInt(btn.dataset.moveIdx, 10), parseInt(btn.dataset.moveDelta, 10));
      });
    });

    this.updateSelectionSummary();
    lucide.createIcons();
  }

  renderPrompts() {
    const container = document.getElementById('bench-prompts-container');
    if (!container) return;

    container.innerHTML = this.prompts.map((text, idx) => `
      <div class="flex items-start gap-2">
        <span class="text-[11px] font-mono text-slate-500 pt-2 w-5 shrink-0">#${idx + 1}</span>
        <textarea rows="2" data-prompt-idx="${idx}"
          placeholder="Enter coding prompt to run cold + 30s warm..."
          class="bench-prompt-input flex-1 bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-100 placeholder-slate-600 focus:outline-none focus:border-cyan-500 font-sans">${LLMUI.escapeHtml(text)}</textarea>
        ${this.prompts.length > 1
          ? `<button type="button" data-remove-prompt="${idx}" title="Remove prompt"
              class="bench-remove-prompt-btn p-1.5 mt-1 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-slate-800">
              <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
            </button>`
          : ''}
      </div>
    `).join('');

    container.querySelectorAll('.bench-prompt-input').forEach(el => {
      el.addEventListener('input', () => {
        const idx = parseInt(el.dataset.promptIdx, 10);
        this.prompts[idx] = el.value;
      });
    });
    container.querySelectorAll('.bench-remove-prompt-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const idx = parseInt(btn.dataset.removePrompt, 10);
        this.prompts.splice(idx, 1);
        this.renderPrompts();
      });
    });

    lucide.createIcons();
  }

  async startQueue() {
    const orderedModels = this.models
      .filter(m => this.selectedModels.has(m.name))
      .map(m => m.name);

    if (!orderedModels.length) {
      alert('Select at least one Ollama model to benchmark.');
      return;
    }
    const cleanPrompts = this.prompts.map(p => p.trim()).filter(Boolean);
    if (!cleanPrompts.length) {
      alert('Enter at least one non-empty prompt.');
      return;
    }

    const payload = {
      base_url: this.getBaseUrl(),
      models: orderedModels,
      prompts: cleanPrompts,
      system_prompt: document.getElementById('bench-system-prompt')?.value.trim() || null,
      temperature: parseFloat(document.getElementById('bench-temperature')?.value ?? 0.2),
      max_tokens: parseInt(document.getElementById('bench-max-tokens')?.value ?? 4096, 10),
      num_ctx: parseInt(document.getElementById('bench-num-ctx')?.value ?? 8192, 10),
      think_mode: document.getElementById('bench-think-mode')?.value || 'default',
      warm_cooldown_seconds: parseFloat(document.getElementById('bench-warm-cooldown')?.value ?? 30),
      model_cooldown_seconds: parseFloat(document.getElementById('bench-model-cooldown')?.value ?? 60),
      timeout_seconds: parseFloat(document.getElementById('bench-timeout')?.value ?? 900),
      cold_reset_between_prompts: document.getElementById('bench-cold-reset-prompts')?.checked ?? true,
    };

    try {
      const res = await fetch('/api/benchmark/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        showNotification('error', 'Could not start benchmark', data.detail || `HTTP ${res.status}`);
        return;
      }

      this.activeJobId = data.job_id;
      this.currentFilename = data.output_file;
      this.setRunningState(true);
      this.connectStream(data.job_id);
      showNotification('info', 'Benchmark Queue Started', `Saving incrementally to benchmarks/${data.output_file}`);
    } catch (err) {
      showNotification('error', 'Start failed', err.message);
    }
  }

  async controlJob(action) {
    if (!this.activeJobId) return;
    try {
      await fetch(`/api/benchmark/${encodeURIComponent(this.activeJobId)}/${action}`, {
        method: 'POST'
      });
    } catch (err) {
      console.error('Control action failed', err);
    }
  }

  async checkActiveJob() {
    try {
      const res = await fetch('/api/benchmark/active');
      if (!res.ok) return;
      const data = await res.json();
      if (data.job) {
        this.applySnapshot(data.job);
        if (data.active) {
          this.setRunningState(true);
          this.connectStream(data.job.job_id);
        }
      }
    } catch (err) {
      console.error('Failed to check active benchmark job', err);
    }
  }

  connectStream(jobId) {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }

    const es = new EventSource(`/api/benchmark/stream/${encodeURIComponent(jobId)}`);
    this.eventSource = es;

    es.onmessage = (msg) => {
      try {
        const event = JSON.parse(msg.data);
        this.handleStreamEvent(event);
      } catch (err) {
        console.error('Malformed benchmark SSE', err);
      }
    };

    es.onerror = () => {
      if (!this.isRunning && this.eventSource) {
        this.eventSource.close();
        this.eventSource = null;
      }
    };
  }

  handleStreamEvent(ev) {
    const type = ev.type;
    if (type === 'snapshot' && ev.snapshot) {
      this.applySnapshot(ev.snapshot);
      return;
    }

    const phaseText = document.getElementById('bench-phase-text');
    const previewBox = document.getElementById('bench-live-preview-box');
    const previewTitle = document.getElementById('bench-live-preview-title');
    const liveThinking = document.getElementById('bench-live-thinking');
    const liveContent = document.getElementById('bench-live-content');
    const countdownBadge = document.getElementById('bench-countdown-badge');

    if (type === 'job_start') {
      this.setStatusPill('running');
      if (phaseText) phaseText.textContent = `Starting queue (${ev.models?.length || 0} models)...`;
      this.updateProgress(0, ev.total_runs || 0);
    } else if (type === 'model_start') {
      if (phaseText) phaseText.textContent = `Model ${ev.model_index + 1}/${ev.total_models}: ${ev.model}`;
    } else if (type === 'phase' && ev.phase === 'pre_unload') {
      if (phaseText) phaseText.textContent = `Unloading models for cold load: ${ev.model}`;
      if (countdownBadge) countdownBadge.classList.add('hidden');
    } else if (type === 'run_start') {
      if (previewBox) previewBox.classList.remove('hidden');
      if (countdownBadge) countdownBadge.classList.add('hidden');
      if (previewTitle) {
        previewTitle.textContent = `${ev.model} • Prompt #${ev.prompt_index + 1} • Run ${ev.run_index} (${ev.run_type})`;
      }
      const telBar = document.getElementById('bench-live-telemetry');
      if (telBar) telBar.classList.remove('hidden');
      if (liveThinking) {
        liveThinking.textContent = '';
        liveThinking.classList.add('hidden');
      }
      if (liveContent) liveContent.textContent = '';
      if (phaseText) {
        phaseText.textContent = `Running ${ev.model} — Run ${ev.run_index} (${ev.run_type})`;
      }
    } else if (type === 'run_telemetry') {
      const telBar = document.getElementById('bench-live-telemetry');
      if (telBar) telBar.classList.remove('hidden');
      const sysCpuEl = document.getElementById('bench-tel-sys-cpu');
      const olCpuEl = document.getElementById('bench-tel-ollama-cpu');
      const ramEl = document.getElementById('bench-tel-ram');
      const ssdEl = document.getElementById('bench-tel-ssd');
      if (sysCpuEl) sysCpuEl.textContent = ev.cpu_system_pct != null ? `${ev.cpu_system_pct}%` : '-';
      if (olCpuEl) olCpuEl.textContent = ev.cpu_ollama_pct != null ? `${ev.cpu_ollama_pct}%` : '-';
      if (ramEl) {
        ramEl.textContent = ev.ram_used_pct != null
          ? `${ev.ram_used_gb ?? '?'}G (${ev.ram_used_pct}%)`
          : '-';
      }
      if (ssdEl) {
        ssdEl.textContent = `R ${ev.ssd_read_mb ?? 0}MB (${ev.ssd_read_mb_s ?? 0}/s) • W ${ev.ssd_write_mb ?? 0}MB (${ev.ssd_write_mb_s ?? 0}/s)`;
      }
    } else if (type === 'run_delta') {
      if (ev.kind === 'thinking' && liveThinking) {
        liveThinking.classList.remove('hidden');
        liveThinking.textContent += ev.delta;
        liveThinking.scrollTop = liveThinking.scrollHeight;
      } else if (ev.kind === 'content' && liveContent) {
        liveContent.textContent += ev.delta;
        liveContent.scrollTop = liveContent.scrollHeight;
      }
    } else if (type === 'cooldown_tick') {
      const label = ev.phase === 'warm_cooldown' ? 'Warm Cooldown' : 'Thermal Cooldown';
      if (phaseText) phaseText.textContent = `${label} (${ev.model}) — ${ev.remaining_seconds}s remaining`;
      if (previewBox) previewBox.classList.remove('hidden');
      if (countdownBadge) {
        countdownBadge.classList.remove('hidden');
        countdownBadge.textContent = `${label}: ${ev.remaining_seconds}s`;
      }
    } else if (type === 'cooldown_skipped') {
      if (countdownBadge) countdownBadge.classList.add('hidden');
    } else if (type === 'run_complete') {
      this.updateProgress(ev.completed_runs, ev.total_runs);
      this.refreshJobSnapshot();
    } else if (type === 'job_complete') {
      this.setRunningState(false);
      this.setStatusPill(ev.status);
      if (countdownBadge) countdownBadge.classList.add('hidden');
      if (phaseText) phaseText.textContent = `Queue ${ev.status} (${ev.completed_runs}/${ev.total_runs} runs)`;
      if (this.eventSource) {
        this.eventSource.close();
        this.eventSource = null;
      }
      this.refreshJobSnapshot();
      this.loadHistoryList();
      showNotification(
        ev.status === 'completed' ? 'success' : 'info',
        `Benchmark ${ev.status}`,
        `Saved JSON ready for download: ${this.currentFilename || ''}`
      );
    }
  }

  async refreshJobSnapshot() {
    if (!this.activeJobId) return;
    try {
      const res = await fetch(`/api/benchmark/status/${encodeURIComponent(this.activeJobId)}`);
      if (!res.ok) return;
      const snap = await res.json();
      this.applySnapshot(snap);
    } catch (err) {
      console.error(err);
    }
  }

  applySnapshot(snap) {
    if (!snap) return;
    this.activeJobId = snap.job_id;
    this.currentFilename = snap.output_file || this.currentFilename;
    this.currentDocument = snap.document || null;

    this.setStatusPill(snap.status);
    this.updateProgress(snap.completed_runs || 0, snap.total_runs || 0);

    const savedEl = document.getElementById('bench-saved-filename');
    if (savedEl && this.currentFilename) {
      savedEl.textContent = `benchmarks/${this.currentFilename}`;
    }

    const dlBtn = document.getElementById('bench-download-json-btn');
    if (dlBtn) dlBtn.disabled = !this.currentDocument && !this.currentFilename;

    const phaseText = document.getElementById('bench-phase-text');
    if (phaseText && snap.current_model) {
      phaseText.textContent = `${snap.current_model} (${snap.phase})`;
    } else if (phaseText && snap.status !== 'running') {
      phaseText.textContent = `Job ${snap.status} (${snap.completed_runs}/${snap.total_runs} runs)`;
    }

    this.renderSummaryTable(this.currentDocument);
  }

  setRunningState(running) {
    this.isRunning = running;
    const startBtn = document.getElementById('bench-start-btn');
    const stopBtn = document.getElementById('bench-stop-btn');
    const skipWaitBtn = document.getElementById('bench-skip-wait-btn');
    const skipModelBtn = document.getElementById('bench-skip-model-btn');
    if (startBtn) startBtn.disabled = running;
    if (stopBtn) stopBtn.disabled = !running;
    if (skipWaitBtn) skipWaitBtn.disabled = !running;
    if (skipModelBtn) skipModelBtn.disabled = !running;
  }

  setStatusPill(status) {
    const pill = document.getElementById('bench-status-pill');
    if (!pill) return;
    const styles = {
      running: 'bg-cyan-950 text-cyan-300 border-cyan-700 animate-pulse',
      completed: 'bg-emerald-950 text-emerald-300 border-emerald-700',
      stopped: 'bg-amber-950 text-amber-300 border-amber-700',
      error: 'bg-rose-950 text-rose-300 border-rose-700',
    };
    const cls = styles[status] || 'bg-slate-800 text-slate-300 border-slate-700';
    pill.className = `text-[11px] font-mono px-2.5 py-0.5 rounded-full border ${cls}`;
    pill.textContent = status || 'idle';
  }

  updateProgress(done, total) {
    const meta = document.getElementById('bench-progress-meta');
    const bar = document.getElementById('bench-progress-bar');
    if (meta) meta.textContent = `${done} / ${total} runs completed`;
    if (bar) {
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      bar.style.width = `${pct}%`;
    }
  }

  renderSummaryTable(doc) {
    const tbody = document.getElementById('bench-results-tbody');
    if (!tbody) return;

    const rows = doc?.summary || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="12" class="px-4 py-8 text-center text-slate-500 font-sans">No completed runs yet.</td></tr>';
      return;
    }

    tbody.innerHTML = rows.map((r, idx) => {
      const status = r.warm_status || r.cold_status || 'pending';
      const statusBadge = status === 'success'
        ? '<span class="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">ok</span>'
        : `<span class="px-1.5 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800">${LLMUI.escapeHtml(status)}</span>`;

      let memCell = '-';
      if (r.compute_memory_label) {
        memCell = r.compute_memory_label;
      } else if (r.vram_percent > 0) {
        memCell = `${r.vram_percent}% VRAM`;
      } else if (r.ram_offload_bytes) {
        memCell = `${(r.ram_offload_bytes / (1024 ** 3)).toFixed(2)} GB (RAM)`;
      }

      const cpuAvg = r.warm_cpu_sys_avg_pct ?? r.cold_cpu_sys_avg_pct;
      const cpuMax = r.warm_cpu_sys_max_pct ?? r.cold_cpu_sys_max_pct;
      const cpuCell = cpuAvg != null ? `${cpuAvg}% / ${cpuMax ?? '?'}%` : '-';

      const ssdR = r.cold_ssd_read_mb != null || r.warm_ssd_read_mb != null
        ? ((r.cold_ssd_read_mb || 0) + (r.warm_ssd_read_mb || 0)).toFixed(1)
        : null;
      const ssdW = r.cold_ssd_write_mb != null || r.warm_ssd_write_mb != null
        ? ((r.cold_ssd_write_mb || 0) + (r.warm_ssd_write_mb || 0)).toFixed(1)
        : null;
      const ssdCell = ssdR != null ? `R:${ssdR} / W:${ssdW}M` : '-';

      return `
        <tr class="hover:bg-slate-800/40 transition-colors">
          <th scope="row" class="px-3 py-2 font-semibold text-cyan-300 sticky left-0 bg-slate-900/95">
            ${LLMUI.escapeHtml(r.model)}
            ${doc.config?.prompts?.length > 1 ? `<span class="text-[9px] text-slate-500 ml-1">#${(r.prompt_index ?? 0) + 1}</span>` : ''}
          </th>
          <td class="px-2.5 py-2 text-slate-300">${r.size_gb != null ? `${LLMUI.escapeHtml(String(r.size_gb))}G` : '-'}</td>
          <td class="px-2.5 py-2 text-slate-300">${r.cold_load_ms != null ? `${LLMUI.escapeHtml(String(Math.round(r.cold_load_ms)))}ms` : '-'}</td>
          <td class="px-2.5 py-2 text-emerald-300 font-semibold">${r.cold_eval_tps != null ? `${LLMUI.escapeHtml(String(r.cold_eval_tps))} t/s` : '-'}</td>
          <td class="px-2.5 py-2 text-cyan-300 font-semibold">${r.warm_eval_tps != null ? `${LLMUI.escapeHtml(String(r.warm_eval_tps))} t/s` : '-'}</td>
          <td class="px-2.5 py-2 text-amber-300">${r.cold_ttft_ms != null ? `${LLMUI.escapeHtml(String(Math.round(r.cold_ttft_ms)))}ms` : '-'}</td>
          <td class="px-2.5 py-2 text-slate-300">${r.warm_eval_tokens ?? r.cold_eval_tokens ?? '-'}</td>
          <td class="px-2.5 py-2 text-slate-300">${LLMUI.escapeHtml(memCell)}</td>
          <td class="px-2.5 py-2 text-slate-300">${LLMUI.escapeHtml(cpuCell)}</td>
          <td class="px-2.5 py-2 text-slate-300">${LLMUI.escapeHtml(ssdCell)}</td>
          <td class="px-2.5 py-2">${statusBadge}</td>
          <td class="px-2.5 py-2 text-right">
            <button type="button" data-inspect-idx="${idx}"
              class="bench-inspect-btn px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-slate-700 text-[10px]">
              View
            </button>
          </td>
        </tr>
      `;
    }).join('');

    tbody.querySelectorAll('.bench-inspect-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const row = rows[parseInt(btn.dataset.inspectIdx, 10)];
        if (row) this.openInspector(row.model, row.prompt_index ?? 0);
      });
    });
  }

  openInspector(modelName, promptIndex) {
    const panel = document.getElementById('bench-inspector-panel');
    const title = document.getElementById('bench-inspector-title');
    const body = document.getElementById('bench-inspector-body');
    if (!panel || !body || !this.currentDocument) return;

    const modelRec = (this.currentDocument.models || []).find(m => m.model === modelName);
    const promptRec = (modelRec?.prompt_runs || []).find(p => p.prompt_index === promptIndex);
    if (!promptRec) return;

    title.textContent = `${modelName} — Prompt #${promptIndex + 1}`;
    body.innerHTML = (promptRec.runs || []).map(run => {
      const m = run.metrics || {};
      const ps = run.residency_ps || {};
      const cm = run.compute_memory || {};
      const tel = run.system_telemetry || {};
      const cpuSys = tel.cpu_system_pct || {};
      const cpuOl = tel.cpu_ollama_pct || {};
      const sysRam = tel.system_ram || {};
      const ssd = tel.disk_io_physical || {};
      const oio = tel.ollama_process_io || {};
      const memHeadline = cm.display_label || `VRAM: ${ps.vram_percent ?? '?'}%`;
      const telHtml = tel.cpu_system_pct
        ? `<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 p-2.5 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono text-slate-300">
            <div><span class="text-slate-400">System CPU:</span> min ${cpuSys.min ?? '-'}% • avg <b>${cpuSys.avg ?? '-'}%</b> • max ${cpuSys.max ?? '-'}%</div>
            <div><span class="text-slate-400">Ollama CPU:</span> min ${cpuOl.min ?? '-'}% • avg <b>${cpuOl.avg ?? '-'}%</b> • max ${cpuOl.max ?? '-'}%</div>
            <div><span class="text-slate-400">System RAM:</span> base ${sysRam.baseline_used_pct ?? '-'}% • avg ${sysRam.avg_used_pct ?? '-'}% • peak <b>${sysRam.max_used_pct ?? '-'}%</b> (&Delta; ${sysRam.delta_mb ?? '-'} MB)</div>
            <div><span class="text-slate-400">SSD Physical:</span> R ${ssd.read_mb ?? '-'} MB (peak ${ssd.peak_read_mb_s ?? '-'} MB/s) • W ${ssd.write_mb ?? '-'} MB (peak ${ssd.peak_write_mb_s ?? '-'} MB/s)</div>
            ${oio.supported ? `<div class="sm:col-span-2"><span class="text-slate-400">Ollama Process I/O:</span> Read ${oio.read_mb ?? 0} MB • Write ${oio.write_mb ?? 0} MB</div>` : ''}
          </div>`
        : '';
      const errHtml = run.error
        ? `<div class="p-2 rounded bg-rose-950/40 border border-rose-800 text-rose-300 font-mono text-[11px]">${LLMUI.escapeHtml(run.error.message || run.status)}</div>`
        : '';
      const thinkHtml = run.response?.thinking
        ? `<details class="bg-slate-950 border border-amber-900/40 rounded-lg p-2">
            <summary class="cursor-pointer text-[11px] font-mono text-amber-300">Thinking Trace (${run.response.thinking.length} chars)</summary>
            <pre class="mt-2 text-[11px] font-mono text-slate-300 whitespace-pre-wrap max-h-48 overflow-y-auto">${LLMUI.escapeHtml(run.response.thinking)}</pre>
          </details>`
        : '';

      return `
        <div class="bg-slate-950/70 border border-slate-800 rounded-xl p-3 space-y-2">
          <div class="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
            <span class="font-bold text-cyan-300">Run ${run.run_index} (${LLMUI.escapeHtml(run.run_type)}) — ${LLMUI.escapeHtml(run.status)}</span>
            <span class="text-slate-400">${LLMUI.escapeHtml(memHeadline)} • done_reason: ${LLMUI.escapeHtml(run.response?.done_reason || '-')}</span>
          </div>
          ${errHtml}
          ${telHtml}
          ${m.verbose_summary_text
            ? `<pre class="p-2.5 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono text-emerald-300 overflow-x-auto">${LLMUI.escapeHtml(m.verbose_summary_text)}</pre>`
            : ''}
          ${thinkHtml}
          <div>
            <div class="text-[11px] font-semibold text-slate-400 mb-1">Response Content:</div>
            <pre class="p-2.5 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-slate-200 whitespace-pre-wrap max-h-64 overflow-y-auto">${LLMUI.escapeHtml(run.response?.content || '')}</pre>
          </div>
        </div>
      `;
    }).join('');

    panel.classList.remove('hidden');
  }

  async loadHistoryList() {
    const select = document.getElementById('bench-history-select');
    if (!select) return;
    try {
      const res = await fetch('/api/benchmark/history');
      if (!res.ok) return;
      const data = await res.json();
      const files = data.files || [];
      select.innerHTML = '<option value="">Saved runs (benchmarks/)</option>' + files.map(f =>
        `<option value="${LLMUI.escapeHtml(f.filename)}">${LLMUI.escapeHtml(f.filename)} (${f.model_count}m • ${LLMUI.escapeHtml(f.status)})</option>`
      ).join('');
    } catch (err) {
      console.error(err);
    }
  }

  async loadResultFile(filename) {
    try {
      const res = await fetch(`/api/benchmark/results/${encodeURIComponent(filename)}`);
      if (!res.ok) return;
      const doc = await res.json();
      this.currentFilename = filename;
      this.currentDocument = doc;
      this.activeJobId = doc.benchmark_id || this.activeJobId;
      this.setStatusPill(doc.status || 'completed');
      const savedEl = document.getElementById('bench-saved-filename');
      if (savedEl) savedEl.textContent = `benchmarks/${filename}`;
      const dlBtn = document.getElementById('bench-download-json-btn');
      if (dlBtn) dlBtn.disabled = false;
      this.renderSummaryTable(doc);
    } catch (err) {
      showNotification('error', 'Failed to load benchmark JSON', err.message);
    }
  }

  downloadCurrentJson() {
    if (this.currentFilename && !this.isRunning) {
      window.location.href = `/api/benchmark/results/${encodeURIComponent(this.currentFilename)}?download=true`;
      return;
    }
    if (this.currentDocument) {
      window.chatController.downloadFile(
        JSON.stringify(this.currentDocument, null, 2),
        this.currentFilename || `benchmark-${Date.now()}.json`,
        'application/json'
      );
    }
  }
}

window.benchmarkController = new BenchmarkController();
