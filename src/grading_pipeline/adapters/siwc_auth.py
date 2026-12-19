"""Sign in with ChatGPT: browser login, credential store and token refresh.

Implements the open-source client flow documented by OpenAI (Registration
and sign-in, Token reference, Profiles and sessions, Errors and recovery;
retrieved 31.10.2026, decision entry of 2026-10-31):

* first registration with ``client_id=dynamic_agent_client``, an
  ``agent_name_hint`` and a stable ``ext_agent_host_id`` per host; later
  sign-ins reuse the issued client ID;
* authorization code flow with PKCE (S256), ``state`` and an OIDC
  ``nonce``, with a loopback callback on ``127.0.0.1`` and path
  ``/auth/callback``;
* full validation of the ID token against OpenAI's published JWKS
  (signature, issuer, audience, expiry, nonce), and a check that the scope
  ``chatgpt.tokens.use.direct`` was granted;
* credentials stored outside the repository with owner-only permissions,
  written atomically; refreshes serialised by a lock, so that two threads or
  processes never race the rotating refresh token.

Nothing in this module is part of a grading result. Tokens are never logged,
printed or written into the repository.

Usage:
    python -m grading_pipeline.adapters.siwc_auth login
    python -m grading_pipeline.adapters.siwc_auth status
    python -m grading_pipeline.adapters.siwc_auth models
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable, Optional

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
MODELS_URL = f"{RESOURCE}/models"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
AGENT_NAME = "grading-pipeline"  # the same on every installation (docs)
SCOPES = (
    "openid profile email offline_access resource.invoke "
    "chatgpt.tokens.use.direct"
)
PLAN_SCOPE = "chatgpt.tokens.use.direct"
CALLBACK_PATH = "/auth/callback"
DEFAULT_PORT = 1455
# Refresh when the access token expires within this margin. Five minutes is
# well above the duration of a single call (median 2.3 to 6.8 s for
# GPT-5.6 Luna in the main runs), so no request starts with a token that
# expires during the call (own reasoning).
REFRESH_MARGIN_S = 300
LOGIN_TIMEOUT_S = 300

_THREAD_LOCK = threading.Lock()


class SIWCAuthError(RuntimeError):
    """Login, validation or refresh failed; the message names the cause."""


def store_dir() -> Path:
    """Directory of the credential store, outside the repository.

    ``GRADING_PIPELINE_SIWC_HOME`` overrides the default, e.g. for tests.
    """
    override = os.environ.get("GRADING_PIPELINE_SIWC_HOME")
    if override:
        return Path(override)
    return Path.home() / ".config" / "grading-pipeline-siwc"


def _credentials_path() -> Path:
    return store_dir() / "credentials.json"


def _write_private(path: Path, text: str) -> None:
    """Write atomically with permissions 0600 (Unix)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def host_id() -> str:
    """The stable ``ext_agent_host_id`` of this host, created once."""
    path = store_dir() / "host_id"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    value = f"urn:uuid:{uuid.uuid4()}"
    _write_private(path, value + "\n")
    return value


def load_credentials() -> Optional[dict]:
    path = _credentials_path()
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_credentials(record: dict) -> None:
    _write_private(_credentials_path(), json.dumps(record, indent=2) + "\n")


@contextlib.contextmanager
def _store_lock():
    """Serialise refreshes across threads and processes (docs: refresh)."""
    with _THREAD_LOCK:
        path = store_dir() / "refresh.lock"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(path, "a+") as fh:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except ImportError:  # not Unix; the thread lock still applies
                pass
            try:
                yield
            finally:
                with contextlib.suppress(Exception):
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def pkce_pair() -> tuple[str, str]:
    """PKCE verifier and its S256 challenge (base64url, no padding)."""
    verifier = _b64url(secrets.token_bytes(32))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    nonce: str,
    code_challenge: str,
    ext_agent_host_id: str,
    id_token_hint: Optional[str] = None,
    login_hint: Optional[str] = None,
) -> str:
    params = {
        "client_id": client_id,
        "ext_agent_host_id": ext_agent_host_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPES,
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": code_challenge,
    }
    if client_id == DYNAMIC_CLIENT_ID:
        params["agent_name_hint"] = AGENT_NAME  # initial registration only
    if id_token_hint:
        params["id_token_hint"] = id_token_hint
    if login_hint:
        params["login_hint"] = login_hint
    return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params, quote_via=urllib.parse.quote)}"


def _post_form(url: str, fields: dict) -> dict:
    body = urllib.parse.urlencode(fields).encode("ascii")
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded",
                 "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(detail)
        except ValueError:
            payload = {"detail": detail}
        code = payload.get("error") or payload.get("code") or "http_error"
        raise SIWCAuthError(f"{url}: HTTP {exc.code}, {code}: {payload}") from None


def _jwks_uri() -> str:
    with urllib.request.urlopen(DISCOVERY_URL, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["jwks_uri"]


def validate_id_token(
    id_token: str,
    *,
    client_id: str,
    nonce: str,
    signing_key_for: Optional[Callable[[str], object]] = None,
) -> dict:
    """Validate the ID token and return its claims (docs, step 4).

    Signature against OpenAI's JWKS, issuer, audience equal to the issued
    client ID, expiry and the nonce of this attempt. ``signing_key_for``
    replaces the JWKS lookup in tests.
    """
    import jwt  # PyJWT, extra "siwc"

    if signing_key_for is None:
        client = jwt.PyJWKClient(_jwks_uri())

        def signing_key_for(token: str):
            return client.get_signing_key_from_jwt(token).key

    try:
        claims = jwt.decode(
            id_token,
            signing_key_for(id_token),
            algorithms=["RS256", "ES256"],
            audience=client_id,
            issuer=ISSUER,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise SIWCAuthError(f"ID token rejected: {exc}") from None
    if claims.get("nonce") != nonce:
        raise SIWCAuthError("ID token rejected: nonce does not match this attempt")
    return claims


def _record_from_tokens(tokens: dict, *, client_id: str, claims: dict,
                        ext_agent_host_id: str) -> dict:
    scopes = sorted(str(tokens.get("scope", "")).split())
    return {
        "email": claims.get("email"),
        "issuer": ISSUER,
        "subject": claims["sub"],
        "client_id": client_id,
        "ext_agent_host_id": ext_agent_host_id,
        "id_token": tokens["id_token"],
        "access_token": tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "token_type": tokens.get("token_type", "Bearer"),
        "expires_in": int(tokens["expires_in"]),
        "scopes": scopes,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "saved_at_epoch": time.time(),
    }


class _CallbackHandler(BaseHTTPRequestHandler):
    result: dict = {}

    def do_GET(self):  # noqa: N802 (http.server naming)
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return
        type(self).result = dict(urllib.parse.parse_qsl(parsed.query))
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(
            "Sign-in received. You can close this window.".encode("utf-8")
        )

    def log_message(self, *args):  # keep codes and tokens out of the console
        return


def login(port: int = DEFAULT_PORT, open_browser: bool = True) -> dict:
    """Run the browser sign-in and store the validated credentials."""
    existing = load_credentials()
    ext_host = host_id()
    client_id = existing["client_id"] if existing else DYNAMIC_CLIENT_ID
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier, challenge = pkce_pair()
    redirect_uri = f"http://127.0.0.1:{port}{CALLBACK_PATH}"

    _CallbackHandler.result = {}
    server = HTTPServer(("127.0.0.1", port), _CallbackHandler)  # before the browser
    server.timeout = 1
    url = authorize_url(
        client_id=client_id, redirect_uri=redirect_uri, state=state,
        nonce=nonce, code_challenge=challenge, ext_agent_host_id=ext_host,
        id_token_hint=existing.get("id_token") if existing else None,
        login_hint=existing.get("email") if existing else None,
    )
    print("Opening the browser for Sign in with ChatGPT.")
    if not open_browser or not webbrowser.open(url):
        # The URL may hold an id_token_hint; it is shown only on request.
        print("Open this address in your browser:\n" + url)
    deadline = time.time() + LOGIN_TIMEOUT_S
    try:
        while not _CallbackHandler.result and time.time() < deadline:
            server.handle_request()
    finally:
        server.server_close()
    callback = _CallbackHandler.result
    if not callback:
        raise SIWCAuthError("no callback received within the time limit")
    if not secrets.compare_digest(callback.get("state", ""), state):
        raise SIWCAuthError("callback state does not match this attempt")
    if "error" in callback:
        raise SIWCAuthError(
            f"authorization failed: {callback['error']} "
            "(ChatGPT plan use may not be enabled)"
        )
    if client_id == DYNAMIC_CLIENT_ID:
        issued = callback.get("client_id")
        if not issued or issued == DYNAMIC_CLIENT_ID:
            raise SIWCAuthError("registration incomplete: no issued client_id")
        client_id = issued
    elif callback.get("client_id") and callback["client_id"] != client_id:
        raise SIWCAuthError("callback returned a different client_id; rejected")

    tokens = _post_form(TOKEN_URL, {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": callback["code"],
        "code_verifier": verifier,
        "redirect_uri": redirect_uri,
        "resource": RESOURCE,
    })
    claims = validate_id_token(tokens["id_token"], client_id=client_id, nonce=nonce)
    if existing and claims["sub"] != existing.get("subject"):
        raise SIWCAuthError(
            "signed-in account differs from the stored account; credentials "
            "were not replaced"
        )
    granted = str(tokens.get("scope", "")).split()
    if PLAN_SCOPE not in granted:
        raise SIWCAuthError(
            f"scope {PLAN_SCOPE} not granted: ChatGPT plan usage is disabled "
            "for this sign-in"
        )
    record = _record_from_tokens(tokens, client_id=client_id, claims=claims,
                                 ext_agent_host_id=ext_host)
    save_credentials(record)
    return record


def _expires_at(record: dict) -> float:
    return float(record["saved_at_epoch"]) + int(record["expires_in"])


def access_token(now: Optional[float] = None) -> str:
    """A valid access token, refreshed under the store lock if needed."""
    with _store_lock():
        record = load_credentials()  # re-read: another process may have refreshed
        if record is None:
            raise SIWCAuthError(
                "not signed in; run: python -m grading_pipeline.adapters.siwc_auth login"
            )
        current = time.time() if now is None else now
        if _expires_at(record) - current > REFRESH_MARGIN_S:
            return record["access_token"]
        tokens = _post_form(TOKEN_URL, {
            "grant_type": "refresh_token",
            "client_id": record["client_id"],
            "refresh_token": record["refresh_token"],
            "resource": RESOURCE,
        })
        granted = str(tokens.get("scope", " ".join(record["scopes"]))).split()
        record.update({
            "access_token": tokens["access_token"],
            "refresh_token": tokens.get("refresh_token", record["refresh_token"]),
            "expires_in": int(tokens["expires_in"]),
            "scopes": sorted(granted),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "saved_at_epoch": time.time() if now is None else now,
        })
        if tokens.get("id_token"):
            record["id_token"] = tokens["id_token"]
        save_credentials(record)
        return record["access_token"]


def list_models() -> list[dict]:
    """Models of the signed-in account (``visibility: list``), in server order."""
    request = urllib.request.Request(
        MODELS_URL, headers={"Authorization": f"Bearer {access_token()}"}
    )
    with urllib.request.urlopen(request, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [
        {"slug": m.get("slug"), "display_name": m.get("display_name")}
        for m in payload.get("models", [])
        if m.get("visibility") == "list"
    ]


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "status"
    if command == "login":
        port = int(argv[1]) if len(argv) > 1 else DEFAULT_PORT
        record = login(port)
        print(f"Signed in as {record['email']} (client {record['client_id']}).")
        print(f"Granted scopes: {' '.join(record['scopes'])}")
        return 0
    if command == "status":
        record = load_credentials()
        if record is None:
            print("Not signed in.")
            return 1
        remaining = int(_expires_at(record) - time.time())
        print(f"Account {record['email']}, client {record['client_id']}, "
              f"host {record['ext_agent_host_id']}")
        print(f"Access token expires in {remaining} s; scopes: {' '.join(record['scopes'])}")
        return 0
    if command == "models":
        for model in list_models():
            print(f"{model['slug']}\t{model['display_name']}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
