"""Optional host-side SOCKS5 dialer for model traffic only."""

from __future__ import annotations

import os
import re
import socket
from typing import Callable
from urllib.parse import unquote, urlsplit


def socks_connector() -> Callable[..., socket.socket] | None:
    """Return a socket.create_connection-compatible dialer, or None for direct TCP."""
    url = os.environ.get("CFUBENCH_SOCKS5")
    if not url:
        return None
    try:
        parsed = urlsplit(url)
        host, port = parsed.hostname, parsed.port
        if (parsed.scheme not in ("socks5", "socks5h") or not host or not port
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or re.search(r"[\s\x00-\x1f]|%(?![0-9a-fA-F]{2})", url)):
            raise ValueError
        username = password = None
        if parsed.username is not None:
            username = unquote(parsed.username, errors="strict")
            password = unquote(parsed.password or "", errors="strict")
            if not all(1 <= len(s.encode()) <= 255 for s in (username, password)):
                raise ValueError
    except ValueError:
        # urlsplit/port errors can contain pieces of the supplied credentials.
        raise ValueError("Invalid CFUBENCH_SOCKS5: expected socks5[h]://[user:password@]host:port") from None

    try:
        from python_socks import ProxyError, ProxyType
        from python_socks.sync import Proxy
    except ImportError:
        raise RuntimeError("CFUBENCH_SOCKS5 requires python-socks; run uv sync --locked") from None

    proxy = Proxy(ProxyType.SOCKS5, host, port, username=username, password=password,
                  rdns=parsed.scheme == "socks5h")

    def connect(address, timeout, source_address=None):
        try:
            return proxy.connect(*address, timeout=timeout, local_addr=source_address)
        except (OSError, ProxyError, ValueError) as exc:
            # Both proxy paths treat OSError as a failed upstream, never retry direct.
            # This message can appear in audit logs and solver-visible HTTP errors.
            raise OSError(f"SOCKS5 connection failed ({type(exc).__name__})") from None

    return connect
