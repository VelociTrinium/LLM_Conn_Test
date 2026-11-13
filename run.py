"""
Entrypoint launcher for Multi-LLM Connection Tester.
Starts the FastAPI web server and opens the browser once it is ready.
"""

import socket
import sys
import threading
import time
import webbrowser

import uvicorn

START_PORT = 8000
MAX_PORT_ATTEMPTS = 20


def find_free_port(start_port: int = START_PORT, max_attempts: int = MAX_PORT_ATTEMPTS) -> int:
    """Return the first port on localhost that nothing is listening on."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def wait_for_server(port: int, timeout: float = 20.0) -> bool:
    """Block until the HTTP server accepts connections (or the timeout lapses)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


def open_browser_when_ready(port: int, timeout: float = 20.0):
    """Open the default browser as soon as the server is actually reachable."""
    def _open():
        if wait_for_server(port, timeout):
            try:
                webbrowser.open(f"http://localhost:{port}")
            except Exception:
                pass

    threading.Thread(target=_open, daemon=True).start()


def main():
    port = find_free_port()
    url = f"http://localhost:{port}"

    print("=" * 60)
    print("⚡ Multi-LLM Connection Tester & Arena")
    print("=" * 60)
    print(f"🚀 Starting server at: {url}")
    print("💡 Providers supported: OpenAI, Anthropic Claude, Gemini, Ollama, vLLM")
    print("🔑 API keys stay in your browser's localStorage - nothing is written to disk.")
    print("Press Ctrl+C to stop the server.")
    print("=" * 60)

    # Launch the browser once the port is actually accepting connections.
    open_browser_when_ready(port)

    try:
        uvicorn.run(
            "app.main:app",
            host="127.0.0.1",
            port=port,
            reload=False,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
