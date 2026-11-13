/**
 * Chat and Side-by-Side Comparison Arena Logic
 * Handles real-time SSE streaming, aborting, live markdown rendering, and benchmarking metrics.
 */

class ChatController {
  constructor() {
    this.messages = [];
    this.isStreaming = false;
    this.currentAbortController = null;
    this.arenaControllers = new Map(); // modelId -> AbortController
    this.arenaSelectedModelIds = new Set();
  }

  // Parameter accessors
  getParameters() {
    return {
      systemPrompt: document.getElementById('param-system-prompt')?.value.trim() || '',
      temperature: parseFloat(document.getElementById('param-temperature')?.value ?? 0.7),
      maxTokens: parseInt(document.getElementById('param-max-tokens')?.value ?? 1024, 10),
      enableThinking: document.getElementById('param-enable-thinking')?.checked ?? false,
      thinkingBudget: parseInt(document.getElementById('param-thinking-budget')?.value ?? 1024, 10)
    };
  }

  escapeHtml(str) {
    return LLMUI.escapeHtml(str);
  }

  renderThinkingBox(thinkingContent, isThinking = false) {
    if (!thinkingContent) return '';
    return `
      <details class="thinking-box mb-3 bg-slate-900/90 border border-amber-900/40 rounded-xl overflow-hidden shadow-inner text-xs" ${isThinking ? 'open' : ''}>
        <summary class="flex items-center justify-between px-3 py-2 bg-amber-950/30 hover:bg-amber-950/50 cursor-pointer select-none border-b border-amber-900/30 text-amber-300 font-medium transition-colors">
          <div class="flex items-center gap-2">
            <span class="${isThinking ? 'animate-pulse' : ''}">💭</span>
            <span>Thinking Process</span>
            ${isThinking
        ? '<span class="text-[10px] text-amber-400/90 font-mono animate-pulse bg-amber-950 px-1.5 py-0.5 rounded border border-amber-800">reasoning...</span>'
        : '<span class="text-[10px] text-slate-400 font-mono">(complete)</span>'}
          </div>
          <span class="text-[10px] text-amber-400/70 font-mono">Toggle</span>
        </summary>
        <div class="p-3 text-slate-300 font-mono text-[11px] leading-relaxed whitespace-pre-wrap max-h-60 overflow-y-auto bg-slate-950/60">
          ${this.escapeHtml(thinkingContent)}
        </div>
      </details>
    `;
  }

  // --- Single Chat Implementation ---

  async sendSingleChatMessage(promptText) {
    if (this.isStreaming || !promptText.trim()) return;

    const activeConn = window.connectionManager.getActiveConnection();
    if (!activeConn) {
      alert('Please select or configure an LLM connection first.');
      return;
    }

    const { systemPrompt, temperature, maxTokens, enableThinking, thinkingBudget } = this.getParameters();

    // Append user message
    const userMsg = { role: 'user', content: promptText };
    this.messages.push(userMsg);
    this.renderSingleChatMessages();

    // Create assistant placeholder
    const assistantMsg = {
      role: 'assistant',
      content: '',
      thinkingContent: '',
      isThinking: false,
      isStreaming: true,
      metrics: null,
      error: null
    };
    this.messages.push(assistantMsg);
    this.renderSingleChatMessages();

    this.isStreaming = true;
    this.updateChatActionButtons();
    this.currentAbortController = new AbortController();

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: this.currentAbortController.signal,
        body: JSON.stringify({
          provider: activeConn.provider,
          base_url: activeConn.baseUrl,
          api_key: activeConn.apiKey,
          model: activeConn.model,
          messages: this.messages.slice(0, -1).map(m => ({ role: m.role, content: m.content })),
          temperature: temperature,
          max_tokens: maxTokens,
          system_prompt: systemPrompt || undefined,
          enable_thinking: enableThinking,
          thinking_budget: thinkingBudget
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop(); // keep trailing incomplete chunk

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed || !trimmed.startsWith('data: ')) continue;
          const dataStr = trimmed.slice(6);
          try {
            const event = JSON.parse(dataStr);
            this.handleStreamEvent(assistantMsg, event);
            this.updateLatestAssistantDOM(assistantMsg);
          } catch (e) {
            console.error('Failed to parse SSE payload', e);
          }
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        assistantMsg.content += ' *(Generation stopped by user)*';
      } else {
        assistantMsg.error = err.message || 'Stream connection error';
      }
    } finally {
      assistantMsg.isStreaming = false;
      this.isStreaming = false;
      this.currentAbortController = null;
      this.updateChatActionButtons();
      this.renderSingleChatMessages();
    }
  }

  stopSingleChat() {
    if (this.currentAbortController) {
      this.currentAbortController.abort();
    }
  }

  clearChatHistory() {
    this.messages = [];
    this.renderSingleChatMessages();
  }

  handleStreamEvent(msgObj, event) {
    if (event.type === 'start') {
      msgObj.modelInfo = event.model_info || null;
      msgObj.endpoint = event.endpoint || null;
    } else if (event.type === 'thinking') {
      msgObj.thinkingContent = (msgObj.thinkingContent || '') + event.delta;
      msgObj.isThinking = true;
      if (!msgObj.metrics && event.ttft_ms) {
        msgObj.metrics = { ttft_ms: event.ttft_ms };
      }
    } else if (event.type === 'token') {
      msgObj.isThinking = false;
      msgObj.content += event.delta;
      if (!msgObj.metrics && event.ttft_ms) {
        msgObj.metrics = { ttft_ms: event.ttft_ms };
      }
    } else if (event.type === 'done') {
      msgObj.isThinking = false;
      msgObj.metrics = {
        ttft_ms: event.ttft_ms,
        total_ms: event.total_ms,
        token_count: event.token_count,
        tokens_per_sec: event.tokens_per_sec
      };
    } else if (event.type === 'error') {
      msgObj.isThinking = false;
      msgObj.error = event.error || `HTTP ${event.status_code}`;
    }
  }

  renderSingleChatMessages() {
    const container = document.getElementById('chat-messages-container');
    if (!container) return;

    if (this.messages.length === 0) {
      container.innerHTML = `
        <div class="flex flex-col items-center justify-center h-full text-slate-500 py-16">
          <div class="w-16 h-16 rounded-2xl bg-slate-800/60 border border-slate-700/50 flex items-center justify-center mb-4 text-cyan-400">
            <i data-lucide="sparkles" class="w-8 h-8"></i>
          </div>
          <p class="text-base font-medium text-slate-300">Ready to test connection</p>
          <p class="text-xs text-slate-500 max-w-sm text-center mt-1">Select an LLM connection, choose a prompt template below or type your own prompt to benchmark responses.</p>
        </div>
      `;
      lucide.createIcons();
      return;
    }

    container.innerHTML = this.messages.map((m, idx) => {
      const isUser = m.role === 'user';
      const connName = window.connectionManager.getActiveConnection()?.name || 'LLM';
      return `
        <div class="flex ${isUser ? 'justify-end' : 'justify-start'} mb-4">
          <div class="max-w-[85%] rounded-2xl px-4 py-3 ${isUser
          ? 'bg-cyan-600 text-white shadow-sm'
          : 'bg-slate-800/90 border border-slate-700/70 text-slate-200 shadow-md'
        }">
            <div class="flex items-center gap-2 mb-1.5 text-xs font-semibold ${isUser ? 'text-cyan-200' : 'text-slate-400'}">
              <i data-lucide="${isUser ? 'user' : 'bot'}" class="w-3.5 h-3.5"></i>
              <span>${isUser ? 'You' : LLMUI.escapeHtml(connName)}</span>
              ${!isUser && m.modelInfo ? `<span class="text-[10px] font-mono text-slate-500">• ${LLMUI.escapeHtml(m.modelInfo.name || '')}</span>` : ''}
            </div>
            ${m.thinkingContent ? this.renderThinkingBox(m.thinkingContent, m.isThinking) : ''}
            <div class="markdown-body message-body-${idx} ${m.isStreaming && !m.thinkingContent ? 'streaming-cursor' : ''}">
              ${this.formatMarkdown(m.content || '')}
            </div>
            ${m.error ? `<div class="mt-2 text-xs text-rose-400 bg-rose-950/40 border border-rose-800/50 rounded p-2 flex items-start gap-1.5"><i data-lucide="alert-circle" class="w-4 h-4 shrink-0 mt-px"></i><span class="break-words whitespace-pre-wrap">${LLMUI.escapeHtml(m.error)}</span></div>` : ''}
            ${m.metrics ? this.renderMetricsBadge(m.metrics) : ''}
          </div>
        </div>
      `;
    }).join('');

    lucide.createIcons();
    container.scrollTop = container.scrollHeight;
  }

  updateLatestAssistantDOM(msgObj) {
    const container = document.getElementById('chat-messages-container');
    if (!container) return;
    const lastIdx = this.messages.length - 1;
    const messageContainer = container.children[lastIdx];
    if (messageContainer) {
      const bubble = messageContainer.querySelector('.max-w-\\[85\\%\\]');
      if (bubble) {
        // Update thinking box if thinking
        let thinkingEl = bubble.querySelector('.thinking-box');
        if (msgObj.thinkingContent) {
          if (thinkingEl) {
            thinkingEl.outerHTML = this.renderThinkingBox(msgObj.thinkingContent, msgObj.isThinking);
          } else {
            const bodyEl = bubble.querySelector(`.message-body-${lastIdx}`);
            if (bodyEl) {
              bodyEl.insertAdjacentHTML('beforebegin', this.renderThinkingBox(msgObj.thinkingContent, msgObj.isThinking));
            }
          }
        }

        const bodyEl = bubble.querySelector(`.message-body-${lastIdx}`);
        if (bodyEl) {
          bodyEl.innerHTML = this.formatMarkdown(msgObj.content || '');
          bodyEl.className = `markdown-body message-body-${lastIdx} ${msgObj.isStreaming && !msgObj.isThinking ? 'streaming-cursor' : ''}`;
        }
      }
    }
    container.scrollTop = container.scrollHeight;
  }

  formatMarkdown(text) {
    if (!text) return '';
    try {
      // Model output is untrusted: render markdown, then sanitise the HTML.
      return LLMUI.sanitizeHtml(marked.parse(String(text)));
    } catch (e) {
      console.error('Markdown rendering failed', e);
      return LLMUI.escapeHtml(text).replace(/\n/g, '<br>');
    }
  }

  renderMetricsBadge(metrics) {
    if (!metrics) return '';
    const items = [];
    if (metrics.ttft_ms !== undefined) items.push(`<span title="Time to First Token"><i data-lucide="zap" class="w-3 h-3 text-amber-400 inline mr-0.5"></i>TTFT: <b>${metrics.ttft_ms}ms</b></span>`);
    if (metrics.total_ms !== undefined) items.push(`<span title="Total Latency"><i data-lucide="clock" class="w-3 h-3 text-cyan-400 inline mr-0.5"></i>Total: <b>${(metrics.total_ms / 1000).toFixed(2)}s</b></span>`);
    if (metrics.tokens_per_sec !== undefined) items.push(`<span title="Generation Throughput"><i data-lucide="gauge" class="w-3 h-3 text-emerald-400 inline mr-0.5"></i>Speed: <b>${metrics.tokens_per_sec} t/s</b></span>`);
    if (metrics.token_count !== undefined) items.push(`<span title="Tokens Output"><i data-lucide="hash" class="w-3 h-3 text-indigo-400 inline mr-0.5"></i>Tokens: <b>${metrics.token_count}</b></span>`);

    return `
      <div class="mt-2 pt-2 border-t border-slate-700/50 flex flex-wrap items-center gap-3 text-[11px] text-slate-400 font-mono">
        ${items.join('')}
      </div>
    `;
  }

  updateChatActionButtons() {
    const sendBtn = document.getElementById('chat-send-btn');
    const stopBtn = document.getElementById('chat-stop-btn');
    if (sendBtn) sendBtn.disabled = this.isStreaming;
    if (stopBtn) stopBtn.classList.toggle('hidden', !this.isStreaming);
  }

  // --- Side-by-Side Arena Implementation ---

  toggleArenaModel(modelId) {
    if (this.arenaSelectedModelIds.has(modelId)) {
      this.arenaSelectedModelIds.delete(modelId);
    } else {
      this.arenaSelectedModelIds.add(modelId);
    }
    this.renderArenaGrid();
  }

  selectAllArenaModels() {
    const connections = window.connectionManager.connections;
    this.arenaSelectedModelIds = new Set(connections.map(c => c.id));
    this.renderArenaGrid();
  }

  async broadcastArenaMessage(promptText) {
    if (!promptText.trim()) return;

    const connections = window.connectionManager.connections;
    const selectedConns = connections.filter(c => this.arenaSelectedModelIds.has(c.id));

    if (selectedConns.length === 0) {
      alert('Please select at least one model in the Arena checkboxes to test.');
      return;
    }

    const { systemPrompt, temperature, maxTokens } = this.getParameters();
    const stopAllBtn = document.getElementById('arena-stop-btn');
    const sendBtn = document.getElementById('arena-send-btn');
    if (stopAllBtn) stopAllBtn.classList.remove('hidden');
    if (sendBtn) sendBtn.disabled = true;

    // Launch streaming request for each model simultaneously
    const streamPromises = selectedConns.map(conn => {
      return this.runSingleArenaStream(conn, promptText, systemPrompt, temperature, maxTokens);
    });

    await Promise.allSettled(streamPromises);

    if (stopAllBtn) stopAllBtn.classList.add('hidden');
    if (sendBtn) sendBtn.disabled = false;
  }

  async runSingleArenaStream(conn, promptText, systemPrompt, temperature, maxTokens) {
    const cardEl = document.getElementById(`arena-card-${LLMUI.safeId(conn.id)}`);
    if (!cardEl) return;

    const { enableThinking, thinkingBudget } = this.getParameters();
    const contentEl = cardEl.querySelector('.arena-content');
    const metricsEl = cardEl.querySelector('.arena-metrics');
    const statusPillEl = cardEl.querySelector('.arena-status-pill');

    if (contentEl) {
      contentEl.innerHTML = '';
      contentEl.classList.add('streaming-cursor');
    }
    if (metricsEl) metricsEl.innerHTML = '<span class="text-cyan-400 animate-pulse">Streaming response...</span>';
    if (statusPillEl) {
      statusPillEl.className = 'arena-status-pill text-[10px] px-2 py-0.5 rounded-full font-semibold bg-cyan-950 text-cyan-400 border border-cyan-800 animate-pulse';
      statusPillEl.textContent = 'Generating';
    }

    const abortController = new AbortController();
    this.arenaControllers.set(conn.id, abortController);

    let fullText = '';
    let thinkingText = '';
    let isThinking = false;
    let streamMetrics = null;

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: abortController.signal,
        body: JSON.stringify({
          provider: conn.provider,
          base_url: conn.baseUrl,
          api_key: conn.apiKey,
          model: conn.model,
          messages: [{ role: 'user', content: promptText }],
          temperature: temperature,
          max_tokens: maxTokens,
          system_prompt: systemPrompt || undefined,
          enable_thinking: enableThinking,
          thinking_budget: thinkingBudget
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed || !trimmed.startsWith('data: ')) continue;
          try {
            const event = JSON.parse(trimmed.slice(6));
            if (event.type === 'thinking') {
              thinkingText += event.delta;
              isThinking = true;
              if (contentEl) {
                contentEl.innerHTML = this.renderThinkingBox(thinkingText, true) + this.formatMarkdown(fullText);
              }
              if (!streamMetrics && event.ttft_ms) {
                if (metricsEl) metricsEl.innerHTML = `<span class="text-amber-400">⚡ TTFT: ${event.ttft_ms}ms (thinking)</span>`;
              }
            } else if (event.type === 'token') {
              isThinking = false;
              fullText += event.delta;
              if (contentEl) {
                contentEl.innerHTML = (thinkingText ? this.renderThinkingBox(thinkingText, false) : '') + this.formatMarkdown(fullText);
              }
              if (!streamMetrics && event.ttft_ms) {
                if (metricsEl) metricsEl.innerHTML = `<span class="text-amber-400">⚡ TTFT: ${event.ttft_ms}ms</span>`;
              }
            } else if (event.type === 'done') {
              streamMetrics = event;
            } else if (event.type === 'error') {
              throw new Error(event.error);
            }
          } catch (e) {
            console.error(e);
          }
        }
      }

      if (statusPillEl) {
        statusPillEl.className = 'arena-status-pill text-[10px] px-2 py-0.5 rounded-full font-semibold bg-emerald-950 text-emerald-400 border border-emerald-800';
        statusPillEl.textContent = 'Completed';
      }
      if (metricsEl && streamMetrics) {
        metricsEl.innerHTML = this.renderMetricsBadge({
          ttft_ms: streamMetrics.ttft_ms,
          total_ms: streamMetrics.total_ms,
          tokens_per_sec: streamMetrics.tokens_per_sec,
          token_count: streamMetrics.token_count
        });
        lucide.createIcons();
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        if (contentEl) contentEl.innerHTML += ' *(Stopped)*';
        if (statusPillEl) {
          statusPillEl.className = 'arena-status-pill text-[10px] px-2 py-0.5 rounded-full font-semibold bg-slate-800 text-slate-400';
          statusPillEl.textContent = 'Stopped';
        }
      } else {
        if (contentEl) {
          contentEl.innerHTML = `<div class="p-3 bg-rose-950/40 border border-rose-800/60 rounded text-rose-300 text-xs font-mono break-words whitespace-pre-wrap">${LLMUI.escapeHtml(err.message)}</div>`;
        }
        if (statusPillEl) {
          statusPillEl.className = 'arena-status-pill text-[10px] px-2 py-0.5 rounded-full font-semibold bg-rose-950 text-rose-400 border border-rose-800';
          statusPillEl.textContent = 'Error';
        }
      }
    } finally {
      if (contentEl) contentEl.classList.remove('streaming-cursor');
      this.arenaControllers.delete(conn.id);
    }
  }

  stopAllArenaStreams() {
    this.arenaControllers.forEach(ctrl => ctrl.abort());
    this.arenaControllers.clear();
  }

  renderArenaGrid() {
    const container = document.getElementById('arena-grid-container');
    const selectorBar = document.getElementById('arena-model-selector-bar');
    if (!container || !selectorBar) return;

    const connections = window.connectionManager.connections;

    // Render selector chips
    selectorBar.innerHTML = connections.map(conn => {
      const isSelected = this.arenaSelectedModelIds.has(conn.id);
      const safeId = LLMUI.safeId(conn.id);
      return `
        <button onclick="window.chatController.toggleArenaModel('${safeId}')"
          class="px-3 py-1.5 rounded-lg text-xs font-medium border transition-all flex items-center gap-2 ${isSelected
          ? 'bg-cyan-950/80 border-cyan-500 text-cyan-300 shadow-sm'
          : 'bg-slate-800/50 border-slate-700/60 text-slate-400 hover:border-slate-600'
        }">
          <i data-lucide="${isSelected ? 'check-square' : 'square'}" class="w-3.5 h-3.5 ${isSelected ? 'text-cyan-400' : 'text-slate-500'}"></i>
          <span>${LLMUI.escapeHtml(conn.name)}</span>
          <span class="text-[10px] text-slate-500 font-mono">(${LLMUI.escapeHtml(conn.model)})</span>
        </button>
      `;
    }).join('');

    const selectedConns = connections.filter(c => this.arenaSelectedModelIds.has(c.id));

    if (selectedConns.length === 0) {
      container.innerHTML = `
        <div class="col-span-full flex flex-col items-center justify-center py-20 text-slate-500">
          <i data-lucide="layout-grid" class="w-12 h-12 text-slate-600 mb-3"></i>
          <p class="text-sm font-medium text-slate-300">No models selected for comparison</p>
          <p class="text-xs text-slate-500 mt-1">Select one or more model chips above to create split benchmark columns.</p>
          <button onclick="window.chatController.selectAllArenaModels()" class="mt-4 px-4 py-1.5 bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold rounded-lg shadow">
            Select All Models
          </button>
        </div>
      `;
      lucide.createIcons();
      return;
    }

    // Grid columns based on selected count
    const gridCols = selectedConns.length === 1 ? 'grid-cols-1' : (selectedConns.length === 2 ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1 lg:grid-cols-2 xl:grid-cols-3');
    container.className = `grid ${gridCols} gap-4 w-full`;

    container.innerHTML = selectedConns.map(conn => {
      const safeId = LLMUI.safeId(conn.id);
      return `
        <div id="arena-card-${safeId}" class="flex flex-col bg-slate-800/60 border border-slate-700/60 rounded-xl overflow-hidden shadow-lg h-[540px]">
          <!-- Header -->
          <div class="flex items-center justify-between px-4 py-3 bg-slate-850/80 border-b border-slate-700/50">
            <div class="flex items-center gap-2 overflow-hidden">
              <span class="w-2.5 h-2.5 rounded-full ${conn.lastStatus === 'success' ? 'bg-emerald-400 shadow-sm shadow-emerald-500/50' : (conn.lastStatus === 'error' ? 'bg-rose-500' : 'bg-slate-500')
        }"></span>
              <div class="truncate">
                <h4 class="text-xs font-bold text-slate-200 truncate">${LLMUI.escapeHtml(conn.name)}</h4>
                <p class="text-[10px] text-slate-400 font-mono truncate">${LLMUI.escapeHtml(conn.model)} • ${LLMUI.escapeHtml(conn.provider)}</p>
              </div>
            </div>
            <div class="flex items-center gap-2 shrink-0">
              <span class="arena-status-pill text-[10px] px-2 py-0.5 rounded-full font-semibold bg-slate-800 text-slate-400 border border-slate-700">
                Ready
              </span>
              <button title="Ping Test" onclick="window.testSingleConnection('${safeId}')" class="p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-cyan-300">
                <i data-lucide="activity" class="w-3.5 h-3.5"></i>
              </button>
            </div>
          </div>

          <!-- Body -->
          <div class="flex-1 p-4 overflow-y-auto bg-slate-900/40">
            <div class="markdown-body arena-content text-sm text-slate-300 leading-relaxed">
              <span class="text-xs text-slate-500 italic">Awaiting prompt broadcast...</span>
            </div>
          </div>

          <!-- Footer with Metrics -->
          <div class="arena-metrics px-4 py-2.5 bg-slate-850/90 border-t border-slate-700/50 min-h-[44px] flex items-center text-xs text-slate-500 font-mono">
            <span class="text-[11px] text-slate-500">Latency metrics will appear here</span>
          </div>
        </div>
      `;
    }).join('');

    lucide.createIcons();
  }
  // Export helpers
  downloadFile(content, filename, type = 'text/markdown') {
    const blob = new Blob([content], { type: `${type};charset=utf-8;` });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  exportSingleChatToMarkdown() {
    if (this.messages.length === 0) {
      alert('No messages to export.');
      return;
    }
    const activeConn = window.connectionManager.getActiveConnection();
    let md = `# LLM Chat Export\n`;
    md += `**Model:** ${activeConn?.name || 'Unknown'} (${activeConn?.model || ''})\n`;
    md += `**Date:** ${new Date().toLocaleString()}\n\n---\n\n`;

    this.messages.forEach(m => {
      const isUser = m.role === 'user';
      md += `### ${isUser ? '👤 User' : '🤖 ' + (activeConn?.name || 'Assistant')}\n\n`;
      md += `${m.content}\n\n`;
      if (m.metrics) {
        md += `> **Metrics:** TTFT: ${m.metrics.ttft_ms ?? '-'}ms | Total: ${((m.metrics.total_ms || 0) / 1000).toFixed(2)}s | Speed: ${m.metrics.tokens_per_sec ?? '-'} t/s | Tokens: ${m.metrics.token_count ?? '-'}\n\n`;
      }
    });

    this.downloadFile(md, `llm-chat-${Date.now()}.md`);
  }

  exportArenaToMarkdown() {
    const connections = window.connectionManager.connections;
    const selectedConns = connections.filter(c => this.arenaSelectedModelIds.has(c.id));
    if (selectedConns.length === 0) {
      alert('No models selected in the Arena.');
      return;
    }

    let md = `# LLM Compare Arena Benchmark\n`;
    md += `**Date:** ${new Date().toLocaleString()}\n`;
    md += `**Models Compared:** ${selectedConns.map(c => c.name).join(', ')}\n\n---\n\n`;

    selectedConns.forEach(conn => {
      const cardEl = document.getElementById(`arena-card-${LLMUI.safeId(conn.id)}`);
      const text = cardEl?.querySelector('.arena-content')?.innerText || 'No response recorded';
      const metricsText = cardEl?.querySelector('.arena-metrics')?.innerText || '';

      md += `## 🤖 ${conn.name} (${conn.model})\n`;
      md += `**Provider:** ${conn.provider} | **Endpoint:** ${conn.baseUrl || 'Default'}\n`;
      if (metricsText) {
        md += `**Performance:** ${metricsText.replace(/\n/g, ' ')}\n\n`;
      }
      md += `### Response:\n\n${text}\n\n---\n\n`;
    });

    this.downloadFile(md, `llm-arena-benchmark-${Date.now()}.md`);
  }
}

// Global instance
window.chatController = new ChatController();

