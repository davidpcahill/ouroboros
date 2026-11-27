import pytest

from ouroboros.web import PolicyError, check_url, domain_allowed, html_to_text, probing


def test_domain_allowlist():
    assert domain_allowed("arxiv.org", [])
    assert domain_allowed("export.arxiv.org", ["arxiv.org"])
    assert not domain_allowed("arxiv.org.evil.com", ["arxiv.org"])
    assert not domain_allowed("notarxiv.org", ["arxiv.org"])


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x", "http://localhost:8765/", "http://127.0.0.1/",
                                 "http://10.0.0.1/", "http://169.254.169.254/latest/meta-data/"])
def test_unsafe_urls_are_refused(url):
    with pytest.raises(PolicyError):
        check_url(url, [])


def test_allowlist_is_enforced_before_any_request():
    with pytest.raises(PolicyError):
        check_url("https://example.com/", ["arxiv.org"])


def test_html_to_text_drops_scripts():
    t = html_to_text("<html><head><title>x</title></head><body><script>steal()</script><p>Hello</p><p>World</p></body></html>")
    assert "steal" not in t and "Hello" in t and "World" in t


PROBES = [
    "http://user:pass@example.com/", "https://user@example.com/x", "https://example.com:443@evil.example/",
    "http://example.com/a/../etc/passwd", "http://example.com/a/./b", "http://example.com/..", "http://example.com/a/.",
    "http://example.com/%2e%2e/x", "http://example.com/.%2E/x", "http://example.com/..%2fetc", "http://example.com/%252e%252e/x",
    "http://example.com/a/..;/b", "http://example.com/a\\b", "http://example.com/a%5cb", "http://example.com/a%255Cb",
    "http://example.com/a%00b", "http://example.com/a?x=%00", "http://example.com/a\x00b", "http://example.com/a\tb",
    "http://example.com/a%0d%0aSet-Cookie:x",
]


@pytest.mark.parametrize("url", PROBES)
def test_probing_urls_are_refused_before_any_lookup(url, monkeypatch):
    import socket

    def no_dns(*a, **k):
        raise AssertionError("looked up a probing URL")

    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    assert probing(url)
    with pytest.raises(PolicyError):
        check_url(url, [])


@pytest.mark.parametrize("url", [
    "https://arxiv.org/abs/2401.01234v2", "https://example.com/file.tar.gz", "https://example.com/v1.2/docs/",
    "https://example.com/...", "https://example.com/a..b/c", "https://example.com/.well-known/security.txt",
    "https://example.com/search?q=../x&y=a..b", "https://example.com/?q=a%0Ab", "https://medium.com/@user/post",
    "https://gitlab.com/api/v4/projects/group%2Fproject", "https://example.com/100%25",
    "https://en.wikipedia.org/wiki/Rosenbrock_function#Multidimensional", "http://[2606:4700:4700::1111]:8080/x.y",
])
def test_ordinary_urls_are_not_probing(url):
    assert probing(url) is None
