"""Unit tests for rendering CWE entries. They use a small inline catalogue."""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from grading_pipeline.rag.cve_filter import cve_tag_for_file
from grading_pipeline.rag.cwe import find_weakness, render_markdown

CATALOG = """<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7"
  xmlns:xhtml="http://www.w3.org/1999/xhtml" Name="CWE" Version="4.99" Date="2026-01-01">
 <Weaknesses>
  <Weakness ID="89" Name="Improper Neutralization of Special Elements used in an SQL Command" Abstraction="Base">
   <Description>The product constructs all or part of an SQL command.</Description>
   <Extended_Description><xhtml:p>Without sufficient removal</xhtml:p><xhtml:p>of syntax.</xhtml:p></Extended_Description>
   <Common_Consequences><Consequence><Scope>Confidentiality</Scope><Scope>Integrity</Scope>
    <Impact>Read Application Data</Impact><Note>Data may be read.</Note></Consequence></Common_Consequences>
   <Potential_Mitigations><Mitigation><Phase>Implementation</Phase>
    <Description><xhtml:p>Use prepared statements.</xhtml:p></Description></Mitigation></Potential_Mitigations>
   <Demonstrative_Examples><Demonstrative_Example>CODE</Demonstrative_Example></Demonstrative_Examples>
  </Weakness>
  <Weakness ID="284" Name="Improper Access Control" Abstraction="Pillar">
   <Description>The product does not restrict access.</Description>
  </Weakness>
 </Weaknesses>
</Weakness_Catalog>"""


def _root():
    return ET.fromstring(CATALOG)


def test_rendering_keeps_content_and_drops_examples():
    text = render_markdown(find_weakness(_root(), 89), "4.99")
    assert text.startswith("# CWE-89: Improper Neutralization")
    assert "Without sufficient removal of syntax." in text
    assert "Scope: Confidentiality, Integrity. Impact: Read Application Data. Data may be read." in text
    assert "Phase Implementation: Use prepared statements." in text
    assert "CODE" not in text


def test_pillar_without_optional_sections_renders():
    text = render_markdown(find_weakness(_root(), 284), "4.99")
    assert "abstraction Pillar" in text and "## Potential mitigations" not in text


def test_unknown_identifier_raises():
    with pytest.raises(KeyError):
        find_weakness(_root(), 1)


def test_cwe_files_carry_no_cve_tag():
    assert cve_tag_for_file(Path("CWE-89.md")) is None
