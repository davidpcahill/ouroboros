"""Host-side web research (web = "host"): GET-only fetches and optional Google search.

Every URL this process fetches is an action the model took, so the domain allowlist
is checked on the first request and on every redirect hop, requests carry no
cookies or credentials, and only http(s) to public hosts is allowed. URLs that look
like probing rather than reading (credentials in the URL, dot-segments or
backslashes in the path, control characters) are refused on every hop too.

The address check runs on the socket actually connected, so a DNS answer that
changes between the check and the request (DNS rebinding) cannot reach a private
service. Two more checks run on that socket: a connection whose peer is this host
(through one of its own public addresses, such as a global IPv6 address) is refused,
and so is an IPv6 peer in the same /64 as the connection's own source address, which
is an on-link device such as the router, a NAS or a printer reached through its
global address. For an on-link peer the kernel picks a source address in the peer's
prefix, so comparing the two /64s needs no list of interfaces. What these checks
cannot see is a LAN device answering on a public address, such as the router's own
WAN IPv4 address reached from inside (NAT hairpin): that peer looks like any other
public host.

Environment proxies are not used by default (proxy="none"): through a proxy the
connected address is the proxy's, so the connection checks would mean nothing.
proxy="env" uses the environment's (or the OS's) proxy settings for networks that
require one. Proxied requests then skip the connection checks (the proxy does the
connecting, with the proxy credentials its settings carry, if any). The allowlist,
the probing check and check_url's DNS check still run on every hop, so a name that
resolves to a private address is still refused, but a DNS answer that changes before
the proxy resolves it is not caught. Hosts the proxy settings exempt (no_proxy) are
connected directly and fully checked.

fetch() can also space requests to one host (min_interval_s) and hands every hop's
URL to the caller's refuse() first; the research session uses that to close, for
the rest of a session, hosts that answered 401, 403 or 407 (AccessDenied).
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from html.parser import HTMLParser

MAX_BYTES = 2_000_000
MAX_CHARS = 20_000
UA = "ouroboros-research/2.0"


class PolicyError(ValueError):
    """The request is not allowed (domain, scheme, private address, probing URL)."""


class AccessDenied(ValueError):
    """The server answered 401, 403 or 407: it refused access to `url`."""

    CODES = (401, 403, 407)

    def __init__(self, url: str, code: int) -> None:
        super().__init__(f"HTTP {code} for {url}")
        self.url, self.code = url, code
        self.host = host_of(url)


PROXY_HINT = 'environment proxies are not used; set research.web_proxy = "env" to use them'


def host_of(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").rstrip(".")


def domain_allowed(host: str, allowed: list[str]) -> bool:
    if not allowed or "*" in allowed:
        return True
    host = host.lower().rstrip(".")
    return any(host == d.lower() or host.endswith("." + d.lower()) for d in allowed)


def _addr(ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """The address in `ip`, without an IPv6 zone and with IPv4-mapped IPv6 unwrapped."""
    addr = ipaddress.ip_address(ip.split("%", 1)[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def public_ip(ip: str) -> bool:
    addr = _addr(ip)
    # is_global excludes private, loopback, link-local, reserved and shared (CGNAT) space.
    return addr.is_global and not addr.is_multicast


_CONTROL = {chr(c) for c in range(0x20)} | {"\x7f"}


def probing(url: str) -> str | None:
    """Why `url` looks like probing rather than reading, or None for an ordinary URL.

    Refused: credentials in the URL (user:pass@host), dot-segments ("." or "..") in the
    path, raw or percent-encoded (%2e%2e, ..%2f, %252e%252e, ..;/), backslashes in the
    path (raw or %5c), and control characters (NUL included) anywhere. Dots inside
    names (file.tar.gz, v1.2) and anything in the query string are fine.
    """
    if any(ch in _CONTROL for ch in url):
        return "the URL contains control characters"
    p = urllib.parse.urlsplit(url)
    if "@" in p.netloc:
        return "the URL carries credentials (user@host)"
    if "%00" in p.query.lower():
        return "the URL contains an encoded NUL character"
    path = p.path
    for _ in range(3):  # double- and triple-encoding included
        decoded = urllib.parse.unquote(path)
        if decoded == path:
            break
        path = decoded
    if any(ch in _CONTROL for ch in path):
        return "the URL path contains encoded control characters"
    if "\\" in path:
        return "the URL path contains a backslash"
    if any(seg.split(";", 1)[0] in (".", "..") for seg in path.split("/")):
        return "the URL path contains a dot-segment (. or ..)"
    return None


def check_url(url: str, allowed: list[str]) -> str:
    why = probing(url)
    if why:
        raise PolicyError(f"{why}; fetch pages by their plain address")
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise PolicyError(f"only http(s) URLs are allowed, got {p.scheme!r}")
    host = p.hostname or ""
    if not host:
        raise PolicyError("URL has no host")
    if not domain_allowed(host, allowed):
        raise PolicyError(f"domain {host!r} is not in the allowlist {allowed}")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve {host}: {e}") from e
    for info in infos:
        if not public_ip(info[4][0]):
            raise PolicyError(f"{host} resolves to a non-public address")
    return url


def connected_to_self(sock: socket.socket) -> bool:
    """True when the socket's peer is this host. A connection to one of the host's own
    addresses (a global IPv6 address, say) takes that same address as its source, so
    peer and local address match. Such an address passes public_ip(), but the
    connection stays on this machine and reaches services bound to every interface."""
    return _addr(sock.getpeername()[0]) == _addr(sock.getsockname()[0])


def on_link(sock: socket.socket) -> bool:
    """True when the peer is an IPv6 address in the same /64 as the socket's own address:
    another device on this host's network (the router, a NAS, a printer) reached
    through its global address, which passes public_ip(). For an on-link peer the
    kernel picks the source address in the peer's prefix (RFC 6724, longest match), so
    the socket's own address is enough. It cannot catch a router answering on its WAN
    IPv4 address (NAT hairpin), which looks like any public host."""
    peer, local = _addr(sock.getpeername()[0]), _addr(sock.getsockname()[0])
    if peer.version != 6 or local.version != 6:
        return False
    return peer in ipaddress.ip_network(f"{local}/64", strict=False)


class _CheckedHTTPConnection(http.client.HTTPConnection):
    """Refuses to send anything once connected to a non-public address, to this host, or
    to another device in this host's IPv6 /64."""

    def connect(self) -> None:
        super().connect()
        ip = self.sock.getpeername()[0]
        if not public_ip(ip):
            self.sock.close()
            self.sock = None
            raise PolicyError(f"{self.host} resolved to a non-public address ({ip}) when connecting")
        if connected_to_self(self.sock):
            self.sock.close()
            self.sock = None
            raise PolicyError(f"{self.host} is an address of this host ({ip}); local services are not fetched")
        if on_link(self.sock):
            self.sock.close()
            self.sock = None
            raise PolicyError(f"{self.host} is on this host's local network ({ip}); local services are not fetched")


# MRO: HTTPSConnection.connect -> _CheckedHTTPConnection.connect -> TCP connect, so the
# address is checked before the TLS handshake.
class _CheckedHTTPSConnection(http.client.HTTPSConnection, _CheckedHTTPConnection):
    pass


def _via_proxy(req: urllib.request.Request) -> bool:
    """True when ProxyHandler routed `req` through a proxy (plain HTTP: the selector is
    the full URL; HTTPS: a CONNECT tunnel). The socket's peer is then the proxy."""
    return req.has_proxy() or bool(req._tunnel_host)


class _CheckedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(http.client.HTTPConnection if _via_proxy(req) else _CheckedHTTPConnection, req)


class _CheckedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        cls = http.client.HTTPSConnection if _via_proxy(req) else _CheckedHTTPSConnection
        return self.do_open(cls, req, context=self._context)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib API
        return None


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "pre"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip() + " ")


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    lines = [ln.strip() for ln in "".join(p.parts).splitlines()]
    return "\n".join(ln for ln in lines if ln)


_pace_lock = threading.Lock()
_next_slot: dict[str, float] = {}


def pace(host: str, interval_s: float) -> None:
    """Space requests to one host at least `interval_s` apart across this process's
    threads, sleeping for the difference. Each caller reserves the next free slot
    under the lock, so concurrent callers queue instead of all going at once."""
    if interval_s <= 0:
        return
    with _pace_lock:
        now = time.monotonic()
        if len(_next_slot) > 4096:  # forget hosts whose slot has passed
            for h in [h for h, t in _next_slot.items() if t <= now]:
                del _next_slot[h]
        at = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = at + interval_s
    if at > now:
        time.sleep(at - now)


def fetch(url: str, allowed: list[str], max_hops: int = 5, timeout: float = 20.0, *,
          proxy: str = "none", min_interval_s: float = 0.0, refuse: Callable[[str], None] | None = None) -> str:
    """GET `url` as text. Every hop passes check_url and then `refuse(url)` (if given,
    it raises PolicyError to refuse), and waits its turn for the host (min_interval_s).
    A 401, 403 or 407 on any hop raises AccessDenied naming that hop's URL."""
    url = url.strip()  # a stray newline from the model is not a control character in the URL
    proxies = urllib.request.ProxyHandler() if proxy == "env" else urllib.request.ProxyHandler({})
    opener = urllib.request.build_opener(proxies, _NoRedirect, _CheckedHTTPHandler, _CheckedHTTPSHandler)
    for _ in range(max_hops):
        check_url(url, allowed)
        if refuse is not None:
            refuse(url)
        pace(host_of(url), min_interval_s)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain,application/json"})
        try:
            with opener.open(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                body = r.read(MAX_BYTES)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                continue
            if e.code in AccessDenied.CODES:
                raise AccessDenied(url, e.code) from e
            raise ValueError(f"HTTP {e.code} for {url}") from e
        except OSError as e:  # URLError, timeouts, refused connections
            if proxy != "env" and urllib.request.getproxies():
                raise ValueError(f"{getattr(e, 'reason', e)} ({PROXY_HINT})") from e
            raise
        text = body.decode("utf-8", "replace")
        if "html" in ctype or text.lstrip().startswith("<"):
            text = html_to_text(text)
        return text[:MAX_CHARS] + ("\n... [truncated]" if len(text) > MAX_CHARS else "")
    raise ValueError("too many redirects")


def google_search(query: str, api_key_env: str, cse_id: str | None, allowed: list[str], n: int = 5) -> list[dict]:
    key = os.environ.get(api_key_env)
    if not key or not cse_id:
        raise ValueError(f"Google search needs ${api_key_env} and research.google_cse_id")
    params = urllib.parse.urlencode({"key": key, "cx": cse_id, "q": query, "num": min(n, 10)})
    with urllib.request.urlopen(f"https://www.googleapis.com/customsearch/v1?{params}", timeout=20) as r:
        data = json.loads(r.read(MAX_BYTES))
    out = []
    for item in data.get("items", []):
        host = urllib.parse.urlparse(item.get("link", "")).hostname or ""
        if domain_allowed(host, allowed):
            out.append({"title": item.get("title"), "url": item.get("link"), "snippet": item.get("snippet")})
    return out
