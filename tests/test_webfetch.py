"""web.fetch checks the address it actually connects to, not a separate DNS answer."""

import http.client
import http.server
import socket
import threading
import time

import pytest

from ouroboros import web

SECRET = b"INTERNAL-SERVICE-SECRET"


REDIRECTS = {"/redirect": "/page", "/to-forbidden": "/forbidden", "/to-probe": "/a/%2e%2e/secret"}
DENIED = {"/forbidden": 403, "/login": 401, "/proxy-auth": 407}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in REDIRECTS:
            self.send_response(302)
            self.send_header("Location", REDIRECTS[self.path])
            self.end_headers()
            return
        if self.path in DENIED:
            self.send_response(DENIED[self.path])
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(SECRET)

    def log_message(self, *args):
        pass


@pytest.fixture
def port():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def dns(monkeypatch):
    """Answer lookups of *.test names from `answers`, one per lookup (the last one repeats)."""
    answers: list[str] = []
    seen: list[str] = []
    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if not str(host).endswith(".test"):
            return real(host, port, *args, **kwargs)
        ip = answers[min(len(seen), len(answers) - 1)]
        seen.append(ip)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return answers, seen


def test_dns_rebinding_to_loopback_is_refused_at_connect_time(port, dns):
    answers, seen = dns
    answers += ["93.184.216.34", "127.0.0.1"]  # public for the check, loopback for the connection
    with pytest.raises(web.PolicyError):
        web.fetch(f"http://rebind.test:{port}/", [])
    assert seen[-1] == "127.0.0.1"


def test_a_name_that_resolves_to_loopback_is_refused_before_connecting(port, dns):
    dns[0].append("127.0.0.1")
    with pytest.raises(web.PolicyError):
        web.fetch(f"http://local.test:{port}/", [])


def test_fetch_follows_redirects_through_the_checked_connections(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    checked: list[str] = []
    monkeypatch.setattr(web, "public_ip", lambda ip: checked.append(ip) or True)
    monkeypatch.setattr(web, "connected_to_self", lambda sock: False)  # the stand-in "public" server is on this host
    assert web.fetch(f"http://ok.test:{port}/redirect", ["ok.test"]) == SECRET.decode()
    assert len(checked) == 4  # lookup and connection, on both hops


def test_https_checks_the_address_before_the_tls_handshake(port):
    conn = web._CheckedHTTPSConnection("127.0.0.1", port, timeout=5)  # a plain HTTP server: a handshake would fail
    with pytest.raises(web.PolicyError):
        conn.connect()


def test_environment_proxies_are_not_used(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    monkeypatch.setattr(web, "connected_to_self", lambda sock: False)
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(k, "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert web.fetch(f"http://ok.test:{port}/page", []) == SECRET.decode()


# This host's own global address (an SLAAC IPv6 address, say) passes public_ip(), but a
# connection to it stays on the machine and reaches services bound to every interface.
# The tests below stand in for such an address with loopback and public_ip() patched
# to accept it, which is what such an address looks like to the first check.


def test_a_public_address_of_this_host_is_refused_at_connect_time(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    with pytest.raises(web.PolicyError, match="address of this host"):
        web.fetch(f"http://own.test:{port}/", [])


def test_a_redirect_to_this_host_is_refused(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    real, calls = web.connected_to_self, []

    def first_hop_elsewhere(sock):  # the first hop stands in for a real public server
        calls.append(sock.getpeername()[0])
        return False if len(calls) == 1 else real(sock)

    monkeypatch.setattr(web, "connected_to_self", first_hop_elsewhere)
    with pytest.raises(web.PolicyError, match="address of this host"):
        web.fetch(f"http://ok.test:{port}/redirect", [])
    assert len(calls) == 2


def test_https_to_this_host_is_refused_before_the_tls_handshake(port, monkeypatch):
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    conn = web._CheckedHTTPSConnection("127.0.0.1", port, timeout=5)  # a plain HTTP server: a handshake would fail
    with pytest.raises(web.PolicyError, match="address of this host"):
        conn.connect()
    assert conn.sock is None


@pytest.fixture
def port6():
    class Server(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6

    try:
        srv = Server(("::1", 0), Handler)
    except OSError:
        pytest.skip("no IPv6 loopback")
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_an_ipv6_address_of_this_host_is_refused(port6, monkeypatch):
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    with pytest.raises(web.PolicyError, match="address of this host"):
        web.fetch(f"http://[::1]:{port6}/", [])


class FakeSock:
    def __init__(self, peer, local):
        self.peer, self.local, self.closed = peer, local, False

    def getpeername(self):
        return self.peer

    def getsockname(self):
        return self.local

    def close(self):
        self.closed = True


OWN = "2600:1700:647e:181f::1481"


@pytest.mark.parametrize("peer, local, own", [
    ((OWN, 80, 0, 0), (OWN, 50123, 0, 0), True),
    ((OWN, 80, 0, 0), ("2600:1700:647e:181f::99", 50123, 0, 0), False),
    (("2606:4700:4700::1111", 443, 0, 0), (OWN, 50123, 0, 0), False),
    (("::ffff:93.184.216.34", 80, 0, 0), ("93.184.216.34", 50123), True),
    (("93.184.216.34", 80), ("192.168.1.20", 50123), False),
])
def test_connected_to_self(peer, local, own):
    assert web.connected_to_self(FakeSock(peer, local)) is own


@pytest.mark.parametrize("cls", [web._CheckedHTTPConnection, web._CheckedHTTPSConnection])
def test_connect_refuses_this_hosts_global_ipv6_address(cls, monkeypatch):
    """The reproduced case: a global IPv6 address of this host, which public_ip() accepts."""
    socks: list[FakeSock] = []

    def tcp_connect(self, local):
        socks.append(FakeSock((OWN, 80, 0, 0), (local, 50123, 0, 0)))
        self.sock = socks[-1]

    monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda self: tcp_connect(self, OWN))
    conn = cls(OWN, 80)
    with pytest.raises(web.PolicyError, match="address of this host"):
        conn.connect()
    assert socks[-1].closed and conn.sock is None

    if cls is web._CheckedHTTPConnection:  # the same peer from a source in another /64 is someone else
        monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda self: tcp_connect(self, "2600:1700:647e:1820::99"))
        conn = cls(OWN, 80)
        conn.connect()
        assert conn.sock is socks[-1] and not socks[-1].closed


# Another device on this host's network (the router, a NAS, a printer) has a global IPv6
# address in the same /64. It passes public_ip(), and the connection to it is not to this
# host, but it is local: the kernel picks a source address in the peer's own prefix.
ROUTER = "2600:1700:647e:181f:e63a:6eff:fe5b:1ef7"


@pytest.mark.parametrize("peer, local, local_net", [
    ((ROUTER, 80, 0, 0), (OWN, 50123, 0, 0), True),
    (("2600:1700:647e:181f::1", 80, 0, 0), (OWN + "%en0", 50123, 0, 0), True),
    ((OWN, 80, 0, 0), ("2600:1700:647e:181f::99", 50123, 0, 0), True),
    (("2600:1700:647e:1820::1", 80, 0, 0), (OWN, 50123, 0, 0), False),  # the next /64 over
    (("2606:4700:4700::1111", 443, 0, 0), (OWN, 50123, 0, 0), False),
    (("::ffff:93.184.216.34", 80, 0, 0), ("93.184.216.35", 50123), False),  # IPv4 is not compared
    (("93.184.216.34", 80), ("93.184.216.35", 50123), False),
])
def test_on_link(peer, local, local_net):
    assert web.on_link(FakeSock(peer, local)) is local_net


@pytest.mark.parametrize("cls", [web._CheckedHTTPConnection, web._CheckedHTTPSConnection])
def test_connect_refuses_a_lan_device_in_this_hosts_ipv6_64(cls, monkeypatch):
    """The reproduced case: the router's EUI-64 global address, in this host's /64."""
    socks: list[FakeSock] = []

    def tcp_connect(self):
        socks.append(FakeSock((ROUTER, 80, 0, 0), (OWN, 50123, 0, 0)))
        self.sock = socks[-1]

    monkeypatch.setattr(http.client.HTTPConnection, "connect", tcp_connect)
    assert web.public_ip(ROUTER) and not web.connected_to_self(FakeSock((ROUTER, 80), (OWN, 1)))
    conn = cls(ROUTER, 80)
    with pytest.raises(web.PolicyError, match="local network"):
        conn.connect()
    assert socks[-1].closed and conn.sock is None


# ---- refused statuses, probing URLs, proxies and pacing ----------------------------


def _public(monkeypatch):
    """The local test server stands in for a public one."""
    monkeypatch.setattr(web, "public_ip", lambda ip: True)
    monkeypatch.setattr(web, "connected_to_self", lambda sock: False)


@pytest.mark.parametrize("path, code", [("/forbidden", 403), ("/login", 401), ("/proxy-auth", 407)])
def test_refused_statuses_raise_access_denied(port, dns, monkeypatch, path, code):
    dns[0].append("127.0.0.1")
    _public(monkeypatch)
    url = f"http://ok.test:{port}{path}"
    with pytest.raises(web.AccessDenied) as e:
        web.fetch(url, [])
    assert (e.value.url, e.value.code, e.value.host) == (url, code, "ok.test")
    assert not isinstance(e.value, web.PolicyError)  # the server refused; no policy was broken


def test_a_refusal_on_a_redirect_hop_names_that_hop_and_every_hop_is_offered_to_refuse(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    _public(monkeypatch)
    seen: list[str] = []
    with pytest.raises(web.AccessDenied) as e:
        web.fetch(f"http://ok.test:{port}/to-forbidden", [], refuse=seen.append)
    assert e.value.url == f"http://ok.test:{port}/forbidden"
    assert seen == [f"http://ok.test:{port}/to-forbidden", f"http://ok.test:{port}/forbidden"]

    def closed(url):
        if url.endswith("/forbidden"):
            raise web.PolicyError("closed")

    with pytest.raises(web.PolicyError, match="closed"):  # refused at the redirect hop, before any request
        web.fetch(f"http://ok.test:{port}/to-forbidden", [], refuse=closed)


def test_a_redirect_to_a_probing_url_is_refused(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    _public(monkeypatch)
    with pytest.raises(web.PolicyError, match="dot-segment"):
        web.fetch(f"http://ok.test:{port}/to-probe", [])


@pytest.fixture
def proxy_net(monkeypatch):
    """A network that needs an HTTP proxy: DNS resolves *.test to a public address, direct
    connections are refused, and only the local proxy answers. Nothing leaves this host."""
    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            b = f"via proxy: {self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    answers = {"docs.test": "93.184.216.34"}
    real_gai, real_cc = socket.getaddrinfo, socket.create_connection

    def gai(host, port, *a, **k):
        if str(host).endswith(".test"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answers.get(host, "127.0.0.1"), port or 0))]
        return real_gai(host, port, *a, **k)

    def cc(addr, *a, **k):
        host = str(addr[0])
        if (answers.get(host, "127.0.0.1") if host.endswith(".test") else host) != "127.0.0.1":
            raise ConnectionRefusedError("direct egress blocked (simulated)")
        return real_cc(addr, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", gai)
    monkeypatch.setattr(socket, "create_connection", cc)
    for k in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(k, f"http://127.0.0.1:{srv.server_address[1]}")
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)
    yield answers
    srv.shutdown()
    srv.server_close()


def test_web_proxy_env_fetches_through_the_proxy(proxy_net):
    assert web.fetch("http://docs.test/page", [], proxy="env") == "via proxy: http://docs.test/page"


def test_web_proxy_env_keeps_the_allowlist_probing_and_dns_checks(proxy_net):
    with pytest.raises(web.PolicyError, match="allowlist"):
        web.fetch("http://docs.test/page", ["arxiv.org"], proxy="env")
    with pytest.raises(web.PolicyError, match="dot-segment"):
        web.fetch("http://docs.test/a/../page", [], proxy="env")
    with pytest.raises(web.PolicyError, match="non-public"):
        web.fetch("http://intranet.test/", [], proxy="env")  # resolves to 127.0.0.1


def test_web_proxy_env_checks_hosts_the_proxy_settings_exempt(proxy_net, port, monkeypatch):
    monkeypatch.setenv("no_proxy", "own.test")
    monkeypatch.setattr(web, "public_ip", lambda ip: True)  # own.test stands in for this host's global address
    with pytest.raises(web.PolicyError, match="address of this host"):
        web.fetch(f"http://own.test:{port}/", [], proxy="env")


def test_web_proxy_none_names_the_setting_when_a_proxy_is_configured(proxy_net):
    with pytest.raises(ValueError, match='research.web_proxy = "env"') as e:
        web.fetch("http://docs.test/page", [])
    assert not isinstance(e.value, web.PolicyError)


def test_pace_spaces_requests_to_one_host(monkeypatch):
    t0 = time.monotonic()
    web.pace("pace-a.test", 0.2)
    web.pace("pace-a.test", 0.2)
    web.pace("pace-b.test", 0.2)  # another host does not wait
    assert 0.18 <= time.monotonic() - t0 < 1.5
    web.pace("pace-c.test", 0)  # 0 turns it off
    t0 = time.monotonic()
    threads = [threading.Thread(target=web.pace, args=("pace-d.test", 0.15)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert time.monotonic() - t0 >= 0.28  # three threads: slots at 0, 0.15 and 0.3 s


def test_fetch_waits_between_requests_to_one_host(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    _public(monkeypatch)
    t0 = time.monotonic()
    for _ in range(2):
        assert web.fetch(f"http://paced.test:{port}/page", [], min_interval_s=0.2) == SECRET.decode()
    assert time.monotonic() - t0 >= 0.18


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "169.254.169.254", "100.64.0.1", "224.0.0.1", "0.0.0.0",
                                "::1", "fe80::1%lo0", "fc00::1", "::ffff:127.0.0.1", "::ffff:169.254.169.254"])
def test_non_public_addresses(ip):
    assert not web.public_ip(ip)


@pytest.mark.parametrize("ip", ["93.184.216.34", "2606:4700:4700::1111", "::ffff:93.184.216.34"])
def test_public_addresses(ip):
    assert web.public_ip(ip)


def test_surrounding_whitespace_is_not_a_probe(port, dns, monkeypatch):
    dns[0].append("127.0.0.1")
    _public(monkeypatch)
    assert web.fetch(f"  http://ok.test:{port}/page\n", []) == SECRET.decode()
