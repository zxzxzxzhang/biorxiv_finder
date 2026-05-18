"""Regression tests for URL construction bugs.

We had a bug where step1 (bioRxiv pubs) and server_detection (bioRxiv details)
were URL-encoding the slash in DOIs to %2F. The bioRxiv API expects literal
slashes in the path (the DOI spans two path segments in the server's parser),
so %2F-encoded URLs effectively never matched.

These tests check the URL strings actually built before any HTTP call, so the
bug can't sneak back in.
"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from biorxiv_finder import server_detection, step1_biorxiv_pubs


def test_step1_url_keeps_literal_slash_in_doi():
    """Step 1 must build /pubs/biorxiv/10.1234/journal.x/na/json (literal /)."""
    captured = {}

    def fake_http(url, **kw):
        captured["url"] = url
        return None  # cause the call to short-circuit cleanly

    with patch.object(step1_biorxiv_pubs, "http_get_json", side_effect=fake_http):
        step1_biorxiv_pubs._try_one_server("biorxiv", "10.1080/09593330.2022.2141663")

    assert "url" in captured
    assert "%2F" not in captured["url"], \
        f"Step 1 URL must not encode slash; got {captured['url']}"
    assert "10.1080/09593330.2022.2141663" in captured["url"], \
        f"Step 1 URL must contain literal DOI; got {captured['url']}"
    print("OK -- test_step1_url_keeps_literal_slash_in_doi")


def test_step1_strips_input_doi():
    """Step 1 should strip whitespace from the DOI before building the URL."""
    captured = {}
    def fake_http(url, **kw):
        captured["url"] = url
        return None
    with patch.object(step1_biorxiv_pubs, "http_get_json", side_effect=fake_http):
        step1_biorxiv_pubs._try_one_server("biorxiv", "  10.1234/x.y  ")
    assert "  " not in captured["url"]
    assert "10.1234/x.y/na/json" in captured["url"]
    print("OK -- test_step1_strips_input_doi")


def test_server_detection_url_keeps_literal_slash():
    """server_detection._fetch_details must also use literal slashes."""
    captured = {}

    def fake_http(url, **kw):
        captured["url"] = url
        return None

    with patch.object(server_detection, "http_get_json", side_effect=fake_http):
        server_detection._fetch_details("biorxiv", "10.1101/2024.06.20.24309876")

    assert "%2F" not in captured["url"], \
        f"server_detection URL must not encode slash; got {captured['url']}"
    assert "10.1101/2024.06.20.24309876" in captured["url"]
    print("OK -- test_server_detection_url_keeps_literal_slash")


def test_step2_crossref_url_already_correct():
    """Step 2 was already using safe='/', verify nothing regresses."""
    from biorxiv_finder import step2_crossref
    captured = {}
    def fake_http(url, **kw):
        captured["url"] = url
        return {"message": {}}
    with patch.object(step2_crossref, "http_get_json", side_effect=fake_http):
        step2_crossref.query_crossref("10.1234/journal.x", cache=None)
    assert "%2F" not in captured["url"]
    assert "10.1234/journal.x" in captured["url"]
    print("OK -- test_step2_crossref_url_already_correct")


def test_dois_with_special_chars_still_encoded():
    """Slashes are kept literal, but other reserved chars (like # ? &) must
    still be percent-encoded so they don't break the URL.
    """
    captured = {}
    def fake_http(url, **kw):
        captured["url"] = url
        return None
    with patch.object(step1_biorxiv_pubs, "http_get_json", side_effect=fake_http):
        # A DOI with # and ? — unusual but possible
        step1_biorxiv_pubs._try_one_server("biorxiv", "10.1234/foo?bar#baz")
    # The slash should remain, but ? and # should be encoded
    assert "%3F" in captured["url"] or "%3f" in captured["url"], \
        f"? should be encoded; got {captured['url']}"
    assert "%23" in captured["url"], f"# should be encoded; got {captured['url']}"
    assert "10.1234/foo" in captured["url"], \
        f"Slash should remain literal; got {captured['url']}"
    print("OK -- test_dois_with_special_chars_still_encoded")


if __name__ == "__main__":
    test_step1_url_keeps_literal_slash_in_doi()
    test_step1_strips_input_doi()
    test_server_detection_url_keeps_literal_slash()
    test_step2_crossref_url_already_correct()
    test_dois_with_special_chars_still_encoded()
    print("\nAll URL construction tests passed.")
