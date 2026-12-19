"""NVD entries of the 26FS Application Security CVEs as knowledge-base text.

Under the decision of 2026-09-30 the Application Security knowledge base holds
the NVD entries of the six CVEs listed in the 26FS task description. They are
fetched from the NVD CVE API 2.0 and rendered as Markdown, one file per CVE,
named by its identifier so that the D6c tag applies
(``rag/cve_filter.cve_tag_for_file``). The raw API response is kept beside the
text for provenance.

Only content fields are rendered: description, CVSS base metrics, weaknesses
(CWE) and CISA KEV fields where present. Each CVSS vector is followed by its
base metrics written out with the NVD field names (open item 77). Change
history, configuration (CPE) lists and the reference URLs are left out, since
they carry no content the rubric criteria refer to; the URLs remain in the raw
API response kept beside the text.
"""
from __future__ import annotations

import json
import re
import urllib.request

NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve_id}"
_CWE = re.compile(r"^CWE-\d+$")


def fetch_cve(cve_id: str, timeout: int = 30) -> dict:
    """Raw NVD API 2.0 response for one CVE."""
    request = urllib.request.Request(
        NVD_API.format(cve_id=cve_id),
        headers={"User-Agent": "grading-pipeline knowledge-base build"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _cve(response: dict) -> dict:
    items = response.get("vulnerabilities", [])
    if len(items) != 1:
        raise ValueError(f"expected one CVE in the response, found {len(items)}")
    return items[0]["cve"]


def cwe_ids(response: dict) -> list[str]:
    """CWE identifiers in the weaknesses section, without NVD placeholders."""
    ids = {
        d.get("value", "")
        for w in _cve(response).get("weaknesses", [])
        for d in w.get("description", [])
    }
    return sorted((i for i in ids if _CWE.match(i)), key=lambda i: int(i[4:]))


# Base metrics per CVSS version, in the order of the NVD response. Threat,
# environmental and supplemental metrics of CVSS 4.0 are not base metrics and
# are left out.
BASE_METRICS = {
    "CVSS 3.1": ("attackVector", "attackComplexity", "privilegesRequired",
                 "userInteraction", "scope", "confidentialityImpact",
                 "integrityImpact", "availabilityImpact"),
    "CVSS 4.0": ("attackVector", "attackComplexity", "attackRequirements",
                 "privilegesRequired", "userInteraction",
                 "vulnConfidentialityImpact", "vulnIntegrityImpact",
                 "vulnAvailabilityImpact", "subConfidentialityImpact",
                 "subIntegrityImpact", "subAvailabilityImpact"),
}
BASE_METRICS["CVSS 3.0"] = BASE_METRICS["CVSS 3.1"]


def _field_label(name: str) -> str:
    """NVD field name in words: attackVector -> Attack Vector."""
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", name).split()
    words = ["Vulnerable System" if w == "vuln" else "Subsequent System" if w == "sub" else w
             for w in words]
    return " ".join(w[:1].upper() + w[1:] for w in words)


def _field_value(value: str) -> str:
    """NVD value in words: ADJACENT_NETWORK -> Adjacent Network."""
    return " ".join(w.capitalize() for w in str(value).split("_"))


def _base_metric_text(label: str, data: dict) -> str:
    parts = [
        f"{_field_label(f)}: {_field_value(data[f])}"
        for f in BASE_METRICS.get(label, ()) if data.get(f) is not None
    ]
    return "; ".join(parts)


def _cvss_lines(metrics: dict) -> list[str]:
    lines = []
    for key, label in (("cvssMetricV40", "CVSS 4.0"), ("cvssMetricV31", "CVSS 3.1"),
                       ("cvssMetricV30", "CVSS 3.0")):
        for m in metrics.get(key, []):
            data = m.get("cvssData", {})
            severity = data.get("baseSeverity") or m.get("baseSeverity", "")
            line = (
                f"- {label} ({m.get('source', 'unknown source')}, {m.get('type', '')}): "
                f"base score {data.get('baseScore')} {severity}, vector {data.get('vectorString')}"
            )
            words = _base_metric_text(label, data)
            if words:
                line += f" ({words})"
            lines.append(line)
    return lines


def render_markdown(response: dict) -> str:
    """Knowledge-base text for one CVE."""
    cve = _cve(response)
    description = next(
        (d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), ""
    )
    parts = [
        f"# {cve['id']}",
        "",
        f"Source: National Vulnerability Database (NVD), published "
        f"{cve.get('published', '')[:10]}, last modified {cve.get('lastModified', '')[:10]}, "
        f"status {cve.get('vulnStatus', '')}.",
        "",
        "## Description",
        "",
        description,
    ]
    cvss = _cvss_lines(cve.get("metrics", {}))
    if cvss:
        parts += ["", "## Severity", "", *cvss]
    cwes = cwe_ids(response)
    if cwes:
        parts += ["", "## Weaknesses", "", *[f"- {c}" for c in cwes]]
    if cve.get("cisaExploitAdd"):
        parts += [
            "",
            "## Known exploitation (CISA KEV)",
            "",
            f"- Name: {cve.get('cisaVulnerabilityName', '')}",
            f"- Added to the catalogue: {cve.get('cisaExploitAdd')}",
            f"- Required action: {cve.get('cisaRequiredAction', '')}",
        ]
    return "\n".join(parts) + "\n"
