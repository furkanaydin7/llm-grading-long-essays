"""CWE entries as knowledge-base text (decision of 2026-10-01).

The entries are taken from the MITRE CWE catalogue in its XML form, one
downloaded file whose version is recorded in the catalogue itself and in
knowledge_base/appsec/SOURCES.md. Each selected weakness is rendered as one
Markdown file named ``CWE-<id>.md``; the name carries no CVE identifier, so
the D6c filter leaves these chunks searchable for every submission.

Rendered fields: name, abstraction, description, extended description,
common consequences and potential mitigations. Demonstrative and observed
examples, detection methods and relationship lists are left out: they are
long, largely code or cross-references, and no rubric criterion refers to
them.
"""
from __future__ import annotations

import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

CWE_XML_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(elem: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in elem if _local(c.tag) == name), None)


def _children(elem: ET.Element | None, name: str) -> list[ET.Element]:
    return [] if elem is None else [c for c in elem if _local(c.tag) == name]


def _text(elem: ET.Element | None) -> str:
    """All text of an element, nested XHTML included, with whitespace collapsed."""
    return "" if elem is None else " ".join(" ".join(elem.itertext()).split())


def load_catalog(path: Path) -> ET.Element:
    """Root element of the CWE catalogue, from the zip or the extracted XML."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".xml"))
            return ET.parse(io.BytesIO(z.read(name))).getroot()
    return ET.parse(path).getroot()


def find_weakness(root: ET.Element, cwe_id: int) -> ET.Element:
    for elem in root.iter():
        if _local(elem.tag) == "Weakness" and elem.get("ID") == str(cwe_id):
            return elem
    raise KeyError(f"CWE-{cwe_id} is not a weakness in this catalogue")


def render_markdown(weakness: ET.Element, version: str) -> str:
    cwe_id, name = weakness.get("ID"), weakness.get("Name")
    parts = [
        f"# CWE-{cwe_id}: {name}",
        "",
        f"Source: MITRE Common Weakness Enumeration (CWE), version {version}; "
        f"abstraction {weakness.get('Abstraction', '')}.",
        "",
        "## Description",
        "",
        _text(_child(weakness, "Description")),
    ]
    extended = _text(_child(weakness, "Extended_Description"))
    if extended:
        parts += ["", "## Extended description", "", extended]
    consequences = _children(_child(weakness, "Common_Consequences"), "Consequence")
    if consequences:
        parts += ["", "## Common consequences", ""]
        for c in consequences:
            scope = ", ".join(_text(s) for s in _children(c, "Scope"))
            impact = ", ".join(_text(i) for i in _children(c, "Impact"))
            note = _text(_child(c, "Note"))
            parts.append(f"- Scope: {scope}. Impact: {impact}." + (f" {note}" if note else ""))
    mitigations = _children(_child(weakness, "Potential_Mitigations"), "Mitigation")
    if mitigations:
        parts += ["", "## Potential mitigations", ""]
        for m in mitigations:
            phase = ", ".join(_text(p) for p in _children(m, "Phase"))
            parts.append((f"- Phase {phase}: " if phase else "- ") + _text(_child(m, "Description")))
    return "\n".join(parts) + "\n"
