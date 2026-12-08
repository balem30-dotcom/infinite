#!/usr/bin/env python3
"""NVIDIA tool server for Claude (MCP).

Hosted: set NVIDIA_API_KEY and MCP_PATH_TOKEN as environment variables (HOSTED=1).
Local:  pip install "mcp<2" httpx ngrok  then  python nvidia_mcp.py
        (it prompts for your key and, optionally, an ngrok authtoken).
The key is only ever read from the environment or typed into the terminal.
"""
import getpass
import os
import pathlib
import secrets
import sys

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.responses import PlainTextResponse

try:
    from mcp.server.transport_security import TransportSecuritySettings
    SECURITY = TransportSecuritySettings(enable_dns_rebinding_protection=False)
except ImportError:
    SECURITY = None

BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = os.environ.get("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
HOSTED = bool(os.environ.get("HOSTED"))
HERE = pathlib.Path(__file__).resolve().parent


def get_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key and HOSTED:
        sys.exit("NVIDIA_API_KEY is not set. Add it in the host's environment variables.")
    if not key:
        key = getpass.getpass("Paste your NVIDIA API key (hidden): ").strip()
    if not key.startswith("nvapi-"):
        sys.exit("That doesn't look like an NVIDIA key (it should start with nvapi-).")
    return key


def get_path_token() -> str:
    """Secret URL path, so only people who know the full link can use the server."""
    env = os.environ.get("MCP_PATH_TOKEN", "").strip()
    if env:
        return env
    f = HERE / ".mcp_path"
    if f.exists():
        return f.read_text().strip()
    token = secrets.token_urlsafe(24)
    f.write_text(token)
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    return token


KEY = get_key()
TOKEN = get_path_token()

kwargs = dict(host=HOST, port=PORT, streamable_http_path=f"/{TOKEN}", stateless_http=True)
if SECURITY is not None:
    kwargs["transport_security"] = SECURITY
mcp = FastMCP("nvidia", **kwargs)


@mcp.custom_route("/health", methods=["GET"])
@mcp.custom_route("/mcp", methods=["GET"])
@mcp.custom_route("/", methods=["GET"])
async def health(request):
    return PlainTextResponse("ok")


@mcp.tool()
async def ask_nvidia(prompt: str, model: str = "", system: str = "",
                     max_tokens: int = 1024, temperature: float = 0.6) -> str:
    """Send a prompt to a model on NVIDIA's API catalog and return its reply.
    Leave model blank for the default; use list_nvidia_models to see options."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {"model": model or DEFAULT_MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature}
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{BASE}/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {KEY}"})
    if r.status_code != 200:
        return f"NVIDIA API error {r.status_code}: {r.text[:500]}"
    return r.json()["choices"][0]["message"]["content"]


@mcp.tool()
async def list_nvidia_models(contains: str = "", limit: int = 50) -> str:
    """List model IDs available on NVIDIA's API catalog, optionally filtered by a substring."""
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"{BASE}/models", headers={"Authorization": f"Bearer {KEY}"})
    if r.status_code != 200:
        return f"NVIDIA API error {r.status_code}: {r.text[:500]}"
    ids = sorted(m["id"] for m in r.json().get("data", []))
    if contains:
        ids = [i for i in ids if contains.lower() in i.lower()]
    return "\n".join(ids[:limit]) or "No models matched."


_listener = None  # keep a reference so a local tunnel stays open


def start_tunnel():
    global _listener
    if HOSTED:
        return None
    try:
        import ngrok
    except ImportError:
        return None
    token = os.environ.get("NGROK_AUTHTOKEN") or getpass.getpass(
        "Paste your ngrok authtoken (hidden, Enter to skip): ").strip()
    if not token:
        return None
    opts = {"authtoken": token}
    if os.environ.get("NGROK_DOMAIN"):
        opts["domain"] = os.environ["NGROK_DOMAIN"]
    try:
        _listener = ngrok.forward(PORT, **opts)
        return _listener.url()
    except Exception as e:  # noqa: BLE001
        print(f"Could not start the ngrok tunnel: {e}")
        return None


if __name__ == "__main__":
    if HOSTED:
        print("Starting NVIDIA tool server (hosted mode).", flush=True)
    else:
        public = start_tunnel()
        print()
        if public:
            print("Add this as a custom connector in Claude (keep it private):")
            print(f"  {public}/{TOKEN}")
        else:
            print(f"Server is running locally. In another terminal run: ngrok http {PORT}")
            print("Then add this as a custom connector (keep it private):")
            print(f"  https://<your-ngrok-domain>/{TOKEN}")
        print("\nLeave this window open while you use it. Ctrl+C to stop.\n")
    mcp.run(transport="streamable-http")
