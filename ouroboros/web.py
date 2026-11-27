"""Host-side web research (web = "host"): GET-only fetches and optional Google search.

Every URL this process fetches is an action the model took, so the domain allowlist
is checked on the first request and on every redirect hop, requests carry no
cookies or credentials, and only http(s) to public hosts is allowed.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

MAX_BYTES = 2_000_000
MAX_CHARS = 20_000
UA = "ouroboros-research/2.0"


class PolicyError(ValueError):
    """The request is not allowed (domain, scheme, private address)."""


def domain_allowed(host: str, allowed: list[str]) -> bool:
    if not allowed or "*" in allowed:
        return True
    host = host.lower().rstrip(".")
    return any(host == d.lower() or host.endswith("." + d.lower()) for d in allowed)


def check_url(url: str, allowed: list[str]) -> str:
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
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise PolicyError(f"{host} resolves to a non-public address")
    return url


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


def fetch(url: str, allowed: list[str], max_hops: int = 5, timeout: float = 20.0) -> str:
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(max_hops):
        check_url(url, allowed)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain,application/json"})
        try:
            with opener.open(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                body = r.read(MAX_BYTES)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                continue
            raise ValueError(f"HTTP {e.code} for {url}") from e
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
