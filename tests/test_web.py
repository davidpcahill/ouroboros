import pytest

from ouroboros.web import PolicyError, check_url, domain_allowed, html_to_text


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
