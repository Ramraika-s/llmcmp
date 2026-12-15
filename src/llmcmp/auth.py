"""Credential persistence and authentication flows for llmcmp Cloud."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import threading
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from pydantic import Field, ValidationError

from llmcmp.models import StrictModel

DEFAULT_API_URL = "https://llmcmp.shivamramraika.com"

_SUCCESS_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>llmcmp CLI Authenticated</title></head>
<body style="font-family:system-ui,sans-serif;background:#0b1120;color:#f8fafc;
             margin:0;padding:2rem;">
  <div style="max-width:28rem;margin:4rem auto;text-align:center;padding:2rem;
              border:1px solid #1e293b;border-radius:12px;background:#111827;">
    <h1 style="margin:0 0 0.5rem;font-size:1.25rem;color:#34d399;">Authenticated!</h1>
    <p style="margin:0;color:#94a3b8;font-size:0.95rem;">
      You can close this tab and return to your terminal.
    </p>
  </div>
</body>
</html>
"""


class AuthError(Exception):
    """Raised when CLI authentication or token verification fails."""


def get_api_url() -> str:
    """Return the configured llmcmp Cloud API base URL without trailing slash."""
    raw = (os.environ.get("LLMCMP_API_URL") or "").strip().rstrip("/")
    return raw or DEFAULT_API_URL


def get_credentials_path() -> Path:
    """Resolve the path to the stored CLI credentials JSON file."""
    config_dir = (os.environ.get("LLMCMP_CONFIG_DIR") or "").strip()
    if config_dir:
        return Path(config_dir) / "credentials.json"

    xdg_home = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
    if xdg_home:
        return Path(xdg_home) / "llmcmp" / "credentials.json"

    return Path.home() / ".config" / "llmcmp" / "credentials.json"


class StoredCredentials(StrictModel):
    """Persisted CLI authentication credentials."""

    token: str = Field(min_length=1)
    email: str | None = None
    api_url: str = DEFAULT_API_URL
    default_org: str = "personal"


class OrgMembership(StrictModel):
    """Organization membership entry returned by `/api/auth/me`."""

    id: str
    slug: str
    name: str
    is_personal: bool = False
    role: str = "member"


class AuthIdentity(StrictModel):
    """Authenticated user identity returned by `/api/auth/me`."""

    user_id: str
    email: str
    organizations: list[OrgMembership] = Field(default_factory=list)


def save_credentials(creds: StoredCredentials) -> Path:
    """Persist credentials to disk with owner-only permissions (0o600 on POSIX)."""
    path = get_credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)

    path.write_text(creds.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if os.name == "posix":
        os.chmod(path, 0o600)
    return path


def load_credentials() -> StoredCredentials | None:
    """Load credentials from `LLMCMP_API_KEY` or the credentials file."""
    env_key = (os.environ.get("LLMCMP_API_KEY") or "").strip()
    if env_key:
        return StoredCredentials(token=env_key, api_url=get_api_url())

    path = get_credentials_path()
    if not path.is_file():
        return None

    try:
        raw_text = path.read_text(encoding="utf-8")
        return StoredCredentials.model_validate_json(raw_text)
    except (OSError, ValidationError) as exc:
        raise AuthError(f"Failed to read credentials from '{path}': {exc}") from exc


def clear_credentials() -> bool:
    """Remove stored credentials file if present."""
    path = get_credentials_path()
    if not path.is_file():
        return False
    path.unlink()
    return True


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = payload.get("error") or payload.get("message")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
    except ValueError:
        pass
    text = response.text.strip()
    return text or f"HTTP {response.status_code}"


async def verify_token(
    token: str,
    *,
    api_url: str | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 15.0,
) -> AuthIdentity:
    """Verify a CLI bearer token against `GET /api/auth/me`."""
    base = (api_url or get_api_url()).rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}

    async def _do_request(http: httpx.AsyncClient) -> httpx.Response:
        return await http.get(f"{base}/api/auth/me", headers=headers, timeout=timeout_s)

    try:
        if client is not None:
            response = await _do_request(client)
        else:
            async with httpx.AsyncClient() as owned_client:
                response = await _do_request(owned_client)
    except httpx.RequestError as exc:
        raise AuthError(f"Failed to reach {base}: {exc}") from exc

    if response.status_code == 401:
        raise AuthError("Invalid or revoked CLI token.")
    if response.status_code != 200:
        raise AuthError(
            f"Authentication check failed ({response.status_code}): "
            f"{_extract_error_detail(response)}"
        )

    try:
        return AuthIdentity.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise AuthError(f"Invalid response from {base}/api/auth/me: {exc}") from exc


async def login_with_password(
    email: str,
    password: str,
    *,
    token_name: str | None = None,
    api_url: str | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 15.0,
) -> StoredCredentials:
    """Authenticate via terminal email/password against `POST /api/auth/cli-login`."""
    base = (api_url or get_api_url()).rstrip("/")
    body: dict[str, str] = {"email": email, "password": password}
    if token_name:
        body["token_name"] = token_name

    async def _do_request(http: httpx.AsyncClient) -> httpx.Response:
        return await http.post(f"{base}/api/auth/cli-login", json=body, timeout=timeout_s)

    try:
        if client is not None:
            response = await _do_request(client)
        else:
            async with httpx.AsyncClient() as owned_client:
                response = await _do_request(owned_client)
    except httpx.RequestError as exc:
        raise AuthError(f"Failed to reach {base}: {exc}") from exc

    if response.status_code == 401:
        raise AuthError("Invalid email or password.")
    if response.status_code != 200:
        raise AuthError(f"Login failed ({response.status_code}): {_extract_error_detail(response)}")

    try:
        data = response.json()
    except ValueError as exc:
        raise AuthError(f"Invalid JSON response from {base}/api/auth/cli-login") from exc

    if not isinstance(data, dict) or not isinstance(data.get("token"), str):
        raise AuthError("Login response did not include a CLI token.")

    personal_org = data.get("personal_org")
    default_org = (
        personal_org if isinstance(personal_org, str) and personal_org.strip() else "personal"
    )
    resp_email = data.get("email") if isinstance(data.get("email"), str) else email

    return StoredCredentials(
        token=data["token"],
        email=resp_email,
        api_url=base,
        default_org=default_org,
    )


async def login_with_browser(
    *,
    api_url: str | None = None,
    timeout_s: float = 180.0,
    open_browser: bool = True,
    on_url: Callable[[str], None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> StoredCredentials:
    """Authenticate via an ephemeral 127.0.0.1 loopback callback and browser flow."""
    base = (api_url or get_api_url()).rstrip("/")
    expected_state = secrets.token_urlsafe(24)
    done_event = threading.Event()
    received: dict[str, str] = {}

    class _CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return

            params = parse_qs(parsed.query)
            state_values = params.get("state", [])
            token_values = params.get("token", [])

            state_val = state_values[0] if state_values else ""
            token_val = token_values[0] if token_values else ""

            if not state_val or not secrets.compare_digest(state_val, expected_state):
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Invalid state parameter.")
                return

            if not token_val:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Missing token parameter.")
                return

            received["token"] = token_val
            body = _SUCCESS_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            done_event.set()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_address[1]
    callback_url = f"http://127.0.0.1:{port}/callback"
    auth_url = f"{base}/auth/cli?{urlencode({'callback': callback_url, 'state': expected_state})}"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        if on_url is not None:
            on_url(auth_url)

        if open_browser:
            with contextlib.suppress(webbrowser.Error, OSError):
                webbrowser.open(auth_url)

        completed = await asyncio.to_thread(done_event.wait, timeout_s)
        if not completed or "token" not in received:
            raise AuthError(
                f"Browser authentication timed out after {int(timeout_s)}s. "
                "Try `lcmp auth login --token <token>` instead."
            )
    finally:
        server.shutdown()
        server.server_close()

    token = received["token"]
    identity = await verify_token(token, api_url=base, client=client)
    personal_org = next(
        (org.slug for org in identity.organizations if org.is_personal),
        "personal",
    )

    return StoredCredentials(
        token=token,
        email=identity.email,
        api_url=base,
        default_org=personal_org,
    )


__all__ = [
    "DEFAULT_API_URL",
    "AuthError",
    "AuthIdentity",
    "OrgMembership",
    "StoredCredentials",
    "clear_credentials",
    "get_api_url",
    "get_credentials_path",
    "load_credentials",
    "login_with_browser",
    "login_with_password",
    "save_credentials",
    "verify_token",
]
