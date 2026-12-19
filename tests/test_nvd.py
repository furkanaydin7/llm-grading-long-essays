"""Unit tests for rendering NVD entries. They use a fixed response, no network."""
import pytest

from grading_pipeline.rag.nvd import cwe_ids, render_markdown

RESPONSE = {
    "vulnerabilities": [{"cve": {
        "id": "CVE-2024-4577",
        "published": "2024-06-09T20:15:11.000",
        "lastModified": "2025-01-01T00:00:00.000",
        "vulnStatus": "Analyzed",
        "descriptions": [{"lang": "en", "value": "Argument injection in PHP-CGI."},
                         {"lang": "es", "value": "Inyeccion."}],
        "metrics": {"cvssMetricV31": [{"source": "nvd@nist.gov", "type": "Primary",
                    "cvssData": {"baseScore": 9.8, "baseSeverity": "CRITICAL",
                                 "vectorString": "CVSS:3.1/AV:N/PR:N",
                                 "attackVector": "NETWORK",
                                 "privilegesRequired": "NONE"}}],
                    "cvssMetricV40": [{"source": "cna", "type": "Secondary",
                    "cvssData": {"baseScore": 8.8, "baseSeverity": "HIGH",
                                 "vectorString": "CVSS:4.0/AV:A",
                                 "attackVector": "ADJACENT_NETWORK",
                                 "vulnConfidentialityImpact": "HIGH",
                                 "exploitMaturity": "NOT_DEFINED"}}]},
        "weaknesses": [{"source": "nvd@nist.gov", "type": "Primary",
                        "description": [{"lang": "en", "value": "CWE-78"},
                                        {"lang": "en", "value": "NVD-CWE-Other"}]},
                       {"source": "cna", "type": "Secondary",
                        "description": [{"lang": "en", "value": "CWE-78"}]}],
        "cisaExploitAdd": "2024-06-12",
        "cisaVulnerabilityName": "PHP-CGI OS Command Injection",
        "cisaRequiredAction": "Apply mitigations.",
        "references": [{"url": "https://example.org/a"}, {"url": "https://example.org/a"}],
    }}]
}


def test_cwe_ids_drop_placeholders_and_duplicates():
    assert cwe_ids(RESPONSE) == ["CWE-78"]


def test_rendering_keeps_content_fields_in_english():
    text = render_markdown(RESPONSE)
    assert text.startswith("# CVE-2024-4577")
    assert "Argument injection in PHP-CGI." in text and "Inyeccion" not in text
    assert "base score 9.8 CRITICAL" in text
    assert "## Known exploitation (CISA KEV)" in text


def test_reference_urls_are_left_out():
    text = render_markdown(RESPONSE)
    assert "example.org" not in text and "## References" not in text


def test_cvss_base_metrics_are_written_out_with_nvd_field_names():
    text = render_markdown(RESPONSE)
    assert "vector CVSS:3.1/AV:N/PR:N (Attack Vector: Network; Privileges Required: None)" in text
    assert "Attack Vector: Adjacent Network; Vulnerable System Confidentiality Impact: High" in text
    assert "Exploit Maturity" not in text


def test_response_without_exactly_one_cve_is_rejected():
    with pytest.raises(ValueError):
        render_markdown({"vulnerabilities": []})
