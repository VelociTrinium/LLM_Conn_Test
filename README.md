# ⚡ Multi-LLM Connection Tester & Arena

A lightweight, high-performance web application to configure, diagnose, and benchmark connections across multiple LLM providers:
- **Cloud Providers**: OpenAI (ChatGPT), Anthropic (Claude), Google Gemini
- **Self-Hosted & Local**: Ollama, vLLM, LM Studio, LocalAI, and any OpenAI-compatible API

---

## ✨ Features

- **🔍 Endpoint Analysis (live, no requests sent)**:
  As you type, the connection modal shows exactly how the tester will talk to your endpoint:
  - the **protocol** in use (OpenAI-compatible / Anthropic Messages / Gemini REST / Ollama native)
  - whether the target is a **hosted cloud API**, a **self-hosted engine** or a **third-party API**
  - the **resolved chat endpoint** and **model-list endpoint** URLs
  - the **authentication style** that will be used for your key
  - whether the **thinking switch** can be forwarded to that endpoint (and why not, when it cannot)
- **📋 Discover Models with details**:
  One click lists every model your API key / URL can reach, together with:
  - capability badges (**Chat**, **Reasoning**, **Vision**)
  - provider facts (owner, creation date, parameter size, quantisation, disk size, context window, max output tokens)
  - a one-line summary per model, e.g. *"o3-mini - supports extended reasoning (thinking mode)"*
  - click any model to load it into the connection form
- **Diagnostic Health Check ("Test Ping")**:
  - Sends a minimal 1-token probe to verify endpoint reachability and credentials.
  - Returns round-trip latency in milliseconds, HTTP response codes, the resolved URL, and actionable troubleshooting guidance (e.g., auth failure, model not pulled, server offline).
- **Dual Interface Modes**:
  - **Single Chat Mode**: Conversational thread with streaming tokens and live performance metrics:
    - ⚡ **Time-to-First-Token (TTFT)** in ms
    - ⏱️ **Total Elapsed Latency**
    - 🚀 **Generation Throughput (tokens/sec)**
    - 📊 **Token Count**
  - **Side-by-Side Compare Arena**:
    - Select 2 or more configured models.
    - Broadcast a single prompt simultaneously.
    - Watch tokens stream into split columns concurrently to benchmark quality, reasoning, and latency side by side.
- **Inference Parameter Controls**:
  - **💭 Model Thinking / Reasoning Toggle**: Enable or disable extended chain-of-thought with an adjustable Thinking Token Budget (supported on Claude 3.7 Sonnet, Gemini 2.5/2.0 Thinking, OpenAI o1/o3-mini, and DeepSeek-R1 / QwQ with live collapsible thought boxes).
  - Adjustable System Prompt
  - Temperature slider (0.0 to 1.5)
  - Max output tokens slider
- **One-Click Prompt Templates**:
  - ⚡ Quick Ping
  - 💻 Rust Fibonacci Benchmark
  - 🧩 Logic Riddle (Farmer, Fox, Goose & Grain)
  - 🚀 Sci-Fi Novel Opening
  - 📋 Structured JSON Entity Extraction
- **📥 Export Benchmarks**:
  Download Single Chat history or Side-by-Side Arena comparison results directly as a clean Markdown report (`.md`).
- **Privacy First (Local Storage)**:
  - All API keys and custom endpoint URLs are stored strictly in your browser's `localStorage`.
  - Keys are sent only in memory per request to the stateless FastAPI backend. No secrets are saved to server disk or logs.

---

## 🚀 Quick Start

### 1. Requirements
- Python 3.10+ installed

```bash
pip install -r requirements.txt
```

### 2. Run the Application

Activate the virtual environment and run `run.py`:

```bash
# Windows
.\.venv\Scripts\python run.py
```

The script starts the FastAPI server on the first free port from `8000` upwards and opens your
default browser once the server is actually reachable.

### 3. Run the Tests

```bash
.\.venv\Scripts\python -m pytest -q
```

---

## 🛠️ Provider Quick Setup Guide

### 🦙 Ollama (Local)
1. Ensure Ollama is running (`ollama serve`).
2. Make sure you have pulled your desired model (e.g., `ollama pull llama3.2`).
3. In the Web UI, click **+ Add**, select the **Ollama** preset:
   - **Provider**: `Ollama`
   - **Base URL**: `http://localhost:11434/v1` (or `http://localhost:11434`)
   - **Model**: `llama3.2`
   - **API Key**: *(leave blank)*
4. Click **Test Ping** to verify connectivity!

> The tester detects the mode from the URL: `/v1` uses the OpenAI-compatible route, everything else
> uses Ollama's native `/api/chat` route (which is also where the `think` switch lives).

### ⚡ vLLM (Self-Hosted / Local)
1. Start your vLLM server:
   ```bash
   python -m vllm.entrypoints.openai.api_server --model mistralai/Mistral-7B-Instruct-v0.3 --port 8000
   ```
2. In the Web UI, click the **vLLM** preset:
   - **Provider**: `vLLM`
   - **Base URL**: `http://localhost:8000/v1`
   - **Model**: Your served model name (e.g., `mistralai/Mistral-7B-Instruct-v0.3`)
   - **API Key**: *(leave blank or supply your bearer token)*
3. Click **Test Ping**.

### 🟢 OpenAI (ChatGPT)
- **Base URL**: `https://api.openai.com/v1`
- **Model**: `gpt-4o`, `gpt-4o-mini`, `o3-mini`
- **API Key**: Your OpenAI API key (`sk-proj-...`)

### 🟠 Anthropic (Claude)
- **Base URL**: `https://api.anthropic.com`
- **Model**: `claude-3-5-sonnet-20241022`, `claude-3-5-haiku-20241022`, `claude-3-7-sonnet`
- **API Key**: Your Anthropic API key (`sk-ant-...`)

### 🔵 Google Gemini
- **Base URL**: `https://generativelanguage.googleapis.com`
- **Model**: `gemini-2.5-flash`, `gemini-2.5-pro`
- **API Key**: Your Google AI Studio API key (`AIzaSy...`)

---

## 📂 Project Structure

```
LLM_Conn_Test/
├── app/
│   ├── main.py              # FastAPI server endpoints
│   │                        #   /api/test-connection, /api/models/discover,
│   │                        #   /api/connection/inspect, /api/models/describe, /api/chat/stream
│   ├── services/
│   │   ├── llm_adapter.py   # Unified async streaming adapter (OpenAI, Claude, Gemini, Ollama)
│   │   ├── ping_tester.py   # Minimal 1-token health check, diagnostics & model discovery
│   │   └── model_catalog.py # Model capability heuristics (reasoning / vision) & summaries
│   └── static/
│       ├── index.html       # Responsive dark-theme dashboard
│       ├── css/style.css    # Custom scrollbars, prose & animations
│       └── js/
│           ├── util.js      # Escaping, HTML sanitisation & formatting helpers
│           ├── connections.js # LocalStorage connection management & discovery
│           ├── chat.js        # SSE streaming consumer & arena split broadcaster
│           └── app.js         # UI coordination, presets, endpoint analysis & templates
├── tests/test_endpoints.py  # 40 unit & integration tests
├── conftest.py              # Makes the project importable from any directory
├── requirements.txt         # Dependencies
├── run.py                   # Automatic browser launcher
└── README.md
```

---

## 🔐 Security Notes

- **All rendered text is escaped.** Model output, upstream error bodies and connection metadata are
  untrusted input; they are escaped (`LLMUI.escapeHtml`) or sanitised (`LLMUI.sanitizeHtml`, backed by
  DOMPurify with an offline-safe fallback) before they reach the DOM.
- **CORS is restricted** to loopback origins (override with `LLM_TESTER_ALLOWED_ORIGINS`).
- **Static assets are revalidated** on every load and version-stamped, so an upgraded front-end is
  never served from a stale browser cache.
- **API keys never touch the server disk** - they live in `localStorage` and are forwarded per request.

---

## ⚙️ Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_TESTER_ALLOWED_ORIGINS` | loopback origins only | Comma separated list of extra CORS origins |
