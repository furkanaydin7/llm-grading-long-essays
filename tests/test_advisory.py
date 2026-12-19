"""Unit tests for advisory text extraction. They use inline HTML, no network."""
from pathlib import Path

from grading_pipeline.rag.advisory import html_to_text, strip_boilerplate
from grading_pipeline.rag.cve_filter import cve_tag_for_file

PARAGRAPH = (
    "An out-of-bounds write vulnerability in the SSL VPN component may allow a "
    "remote unauthenticated attacker to execute arbitrary code via crafted "
    "HTTP requests. Upgrade to a fixed version or disable the SSL VPN. "
)
HTML = f"""<html><head><title>PSIRT</title></head><body>
<nav><a href="/">Home</a> | <a href="/products">Products</a></nav>
<div id="cookie-banner">We use cookies. Accept all cookies?</div>
<article><h1>Out-of-bound write in sslvpnd</h1>
<p>{PARAGRAPH * 3}</p>
<table><tr><th>Version</th><th>Solution</th></tr><tr><td>7.4.0 through 7.4.2</td><td>Upgrade to 7.4.3</td></tr></table>
</article>
<footer>Copyright 2026 Vendor. Privacy. Terms.</footer></body></html>"""


def test_main_text_and_table_are_kept_with_provenance():
    text = html_to_text(HTML, "CVE-2024-21762", "https://example.org/a")
    assert text.startswith("# Vendor advisory for CVE-2024-21762")
    assert "Source: https://example.org/a" in text
    assert "out-of-bounds write vulnerability" in text
    assert "Upgrade to 7.4.3" in text


def test_navigation_is_dropped():
    text = html_to_text(HTML, "CVE-2024-21762", "https://example.org/a")
    assert "Products" not in text


def test_empty_page_yields_empty_text():
    assert html_to_text("<html><body></body></html>", "CVE-2024-21762", "u") == ""


def test_advisory_file_carries_the_cve_tag():
    assert cve_tag_for_file(Path("CVE-2024-21762_vendor-advisory.md")) == "CVE-2024-21762"


# -- open item 78: GitHub advisory header values ------------------------------

GITHUB_HEADER = """<div><h2 class="text-small">Package</h2>
<div><span>No package listed</span></div></div>
<div><h2 class="text-small">Affected versions</h2>
<div>&lt; 8.3.8</div><div>&lt; 8.2.20</div></div>
<div><h2 class="text-small">Patched versions</h2>
<div>8.3.8</div><div>8.2.20</div></div>
<h2>Description</h2><p>Text</p>"""


def test_github_header_values_are_read():
    from grading_pipeline.rag.advisory import github_advisory_fields

    assert github_advisory_fields(GITHUB_HEADER) == {
        "Package": ["No package listed"],
        "Affected versions": ["< 8.3.8", "< 8.2.20"],
        "Patched versions": ["8.3.8", "8.2.20"],
    }


def test_empty_github_labels_are_filled_and_other_text_is_untouched():
    from grading_pipeline.rag.advisory import _restore_github_fields

    body = "Title\nPackage\nAffected versions\nPatched versions\nDescription"
    filled = _restore_github_fields(body, GITHUB_HEADER)
    assert "Affected versions: < 8.3.8, < 8.2.20" in filled
    assert "Patched versions: 8.3.8, 8.2.20" in filled
    assert filled.startswith("Title\n") and filled.endswith("\nDescription")
    unrelated = "Title\nAffected versions\n< 8.0.0\nPatched versions\n8.0.0"
    assert _restore_github_fields(unrelated, GITHUB_HEADER) == unrelated


# -- open item 77: boilerplate is removed whichever vendor issued the advisory

def test_disclaimer_download_notice_and_revision_table_are_removed():
    body = "\n".join([
        "- There are no workarounds that address this vulnerability.",
        "- Version Description Section Status Date 1.1 Updated table. Final 2026-FEB-13",
        "- SOFTWARE DOWNLOADS AND TECHNICAL SUPPORT The support page provides downloads.",
        "LEGAL DISCLAIMER DETAILS THIS DOCUMENT IS PROVIDED ON AN AS IS BASIS.",
    ])
    cleaned, removed = strip_boilerplate(body)
    assert cleaned == "- There are no workarounds that address this vulnerability."
    assert len(removed) == 3


def test_timeline_heading_and_dated_lines_are_removed_and_later_text_kept():
    body = "Virtual Patch\nYes\nTimeline\n2024-02-08: Initial publication\n2024-02-23: Added versions\nCredits"
    cleaned, removed = strip_boilerplate(body)
    assert cleaned == "Virtual Patch\nYes\nCredits"
    assert removed[0] == "Timeline" and len(removed) == 3


def test_dated_lines_outside_a_history_are_kept():
    body = "2024-02-08: the vendor released a fix"
    assert strip_boilerplate(body) == (body, [])
