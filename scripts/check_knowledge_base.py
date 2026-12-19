"""Verify the two knowledge bases against their sources.

Checks completeness against the decisions on the knowledge-base composition
(decision log, 2026-09-30 and 2026-10-01) and fidelity to the downloads kept
in knowledge_base/*/_source/. Read-only; writes docs/knowledge_base_check.md.

    GRC: every PDF line of at least 25 characters of the indexed part (the
         whole PDF, or the part named in rag/kb_text.INDEXED_SECTIONS) is found in the text file
         (ligatures normalised; a word fragment divided at the line end is
         left out of the comparison, since the text file rejoins it); NIST CSF 2.0 Functions, Categories and
         Subcategories and the FADP articles are counted.
    Application Security: OWASP Top 10:2021 pages have their sections; CWE
         entries match the CWE XML (name, description, number of consequences
         and mitigations); NVD entries match the API responses (description,
         CVSS vectors, CWE ids, a CWE file for each named CWE); version numbers
         in each vendor advisory page are found in its text file.
    Both: no control, ligature or replacement characters; share of reference
         URL lines in NVD files; words hyphenated at line breaks.

Usage:
    PYTHONPATH=src python3 scripts/check_knowledge_base.py
"""
from __future__ import annotations

import html as htmllib
import json
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

KB = Path("knowledge_base")
REPORT = Path("docs/knowledge_base_check.md")
LIG = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
GRC_PDFS = {
    "nist_csf_2.0.md": "NIST.CSWP.29.pdf",
    "nfadp.md": "fedlex_235.1_en.pdf",
    "ncsc_healthcare_2022.md": "empfehlungen_cybersicherheit_gesundheitssektor_en.pdf",
}
OWASP_SECTIONS = ["Overview", "Description", "How to Prevent",
                  "Example Attack Scenarios", "References", "List of Mapped CWEs"]
VERSION = re.compile(r"\b\d+\.\d+(?:\.\d+)+\b")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quality(text: str) -> str:
    ctrl = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text))
    lig = len(re.findall("[ﬀ-ﬄ]", text))
    repl = text.count("�")
    hyph = len(re.findall(r"[a-z]-\n\s*[a-z]", text))
    return f"control {ctrl}, ligature {lig}, replacement {repl}, hyphenated line breaks {hyph}"


from grading_pipeline.rag.kb_text import INDEXED_SECTIONS, extract_between  # noqa: E402

_BROKEN_END = re.compile(r"[A-Za-z]*[a-z]-$")


def check_grc(out: list[str]) -> None:
    import pymupdf

    out += ["## GRC", "", "| File | PDF pages | PDF lines checked | missing | quality |", "|---|---|---|---|---|"]
    notes = []
    for md, pdf in GRC_PDFS.items():
        pages = [p.get_text() for p in pymupdf.open(KB / "grc" / "_source" / pdf)]
        n_pages = len(pages)
        if pdf in INDEXED_SECTIONS:
            # Only the indexed part is compared (open item 92).
            pages = [extract_between("\n".join(pages), *INDEXED_SECTIONS[pdf])]
        text = (KB / "grc" / md).read_text(encoding="utf-8")
        flat = norm(text)
        # A word divided at the line end is rejoined in the text file (open
        # item 77), so the trailing fragment is not compared.
        lines = [_BROKEN_END.sub("", norm(l)) for p in pages for l in p.splitlines()
                 if len(norm(l)) >= 25]
        missing = sorted({l for l in lines if norm(l.translate(LIG)) not in flat})
        out.append(f"| `{md}` | {n_pages} | {len(lines)} | {len(missing)} | {quality(text)} |")
        notes += [f"- `{md}` missing: {m}" for m in missing]
    csf = (KB / "grc" / "nist_csf_2.0.md").read_text(encoding="utf-8")
    subs = sorted(set(re.findall(r"\b((?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}-\d{2}):", csf)))
    cats = sorted(set(re.findall(r"\(((?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2})\)", csf)))
    per_fn = {f: sum(s.startswith(f) for s in subs) for f in ["GV", "ID", "PR", "DE", "RS", "RC"]}
    fadp = (KB / "grc" / "nfadp.md").read_text(encoding="utf-8")
    arts = sorted({int(a) for a in re.findall(r"(?m)^\s*Art\.\s*(\d+)\b", fadp)})
    gaps = [i for i in range(1, max(arts) + 1) if i not in arts]
    out += ["", *notes, "",
            f"NIST CSF 2.0: {len(cats)} Categories and {len(subs)} Subcategories with their "
            f"text ({', '.join(f'{k} {v}' for k, v in per_fn.items())}).",
            f"FADP: articles 1 to {max(arts)} at line start, gaps: {gaps or 'none'}.", ""]


def check_appsec(out: list[str]) -> None:
    base = KB / "appsec"
    out += ["## Application Security", "", "### OWASP Top 10:2021", "",
            "| File | characters | sections present |", "|---|---|---|"]
    for f in sorted(base.glob("owasp_*.md")):
        t = f.read_text(encoding="utf-8")
        present = [s for s in OWASP_SECTIONS if re.search(rf"(?m)^## {re.escape(s)}", t)]
        out.append(f"| `{f.name}` | {len(t):,} | {len(present)} of {len(OWASP_SECTIONS)} |")

    z = zipfile.ZipFile(base / "_source" / "cwec_latest.xml.zip")
    xml = z.read(z.namelist()[0]).decode("utf-8")
    version = re.search(r'Version="([^"]+)"', xml).group(1)
    out += ["", f"### CWE entries (catalogue version {version})", "",
            "| File | name | description | consequences (XML / file) | mitigations (XML / file) |",
            "|---|---|---|---|---|"]
    cwe_files = set()
    for f in sorted(base.glob("CWE-*.md"), key=lambda p: int(p.stem[4:])):
        n = f.stem[4:]
        cwe_files.add(f.stem)
        w = re.search(rf'<Weakness ID="{n}" Name="([^"]+)"[^>]*>(.*?)</Weakness>', xml, re.S)
        name, body = htmllib.unescape(w.group(1)), w.group(2)
        desc = norm(htmllib.unescape(re.search(r"<Description>(.*?)</Description>", body, re.S).group(1)))
        t = f.read_text(encoding="utf-8")
        cons = t.split("## Common consequences")[1].split("\n## ")[0] if "## Common consequences" in t else ""
        miti = t.split("## Potential mitigations")[1].split("\n## ")[0] if "## Potential mitigations" in t else ""
        out.append(
            f"| `{f.name}` | {'ok' if name in t else 'MISSING'} | {'ok' if desc in norm(t) else 'MISSING'} | "
            f"{len(re.findall(r'<Consequence>', body))} / {len(re.findall(r'(?m)^- ', cons))} | "
            f"{len(re.findall(r'<Mitigation[ >]', body))} / {len(re.findall(r'(?m)^- ', miti))} |")

    out += ["", "### NVD entries", "",
            "| CVE | description | CVSS vectors | CWE ids | CWE file for each | reference-URL share |",
            "|---|---|---|---|---|---|"]
    for j in sorted((base / "_source").glob("*.nvd.json")):
        cve = json.loads(j.read_text(encoding="utf-8"))["vulnerabilities"][0]["cve"]
        t = (base / f"{cve['id']}.md").read_text(encoding="utf-8")
        desc = next(d["value"] for d in cve["descriptions"] if d["lang"] == "en")
        vecs = {m["cvssData"]["vectorString"] for ms in cve.get("metrics", {}).values()
                for m in ms if "cvssData" in m}
        cwes = {d["value"] for w in cve.get("weaknesses", []) for d in w["description"]
                if d["value"].startswith("CWE-")}
        share = sum(len(l) + 1 for l in t.splitlines() if l.startswith("- http")) / len(t)
        out.append(
            f"| {cve['id']} | {'ok' if norm(desc) in norm(t) else 'MISSING'} | "
            f"{sum(v in t for v in vecs)} of {len(vecs)} | {sum(c in t for c in cwes)} of {len(cwes)} | "
            f"{'yes' if cwes <= cwe_files else 'NO: ' + ', '.join(sorted(cwes - cwe_files))} | {share:.0%} |")

    out += ["", "### Vendor advisories", "",
            "| File | characters | version numbers in page | missing in file | quality |", "|---|---|---|---|---|"]
    for h in sorted((base / "_source").glob("*_vendor-advisory.html")):
        page = h.read_text(encoding="utf-8", errors="replace")
        page = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", page)
        page_text = norm(htmllib.unescape(re.sub(r"<[^>]+>", " ", page)))
        t = (base / h.name.replace(".html", ".md")).read_text(encoding="utf-8")
        in_page, in_file = set(VERSION.findall(page_text)), set(VERSION.findall(t))
        miss = sorted(in_page - in_file)
        out.append(f"| `{h.name.replace('.html', '.md')}` | {len(t):,} | {len(in_page)} | "
                   f"{', '.join(miss) or 'none'} | {quality(t)} |")


def check_scope(out: list[str]) -> None:
    hits = []
    for f in sorted(KB.glob("*/*.md")):
        if f.name.lower() == "sources.md":
            continue
        t = f.read_text(encoding="utf-8")
        for term in ["ISO/IEC 27001", "COBIT 2019", "lab_description", "Assessment criteria"]:
            if term in t:
                hits.append(f"`{f}`: {term}")
    out += ["", "## Scope", "",
            "Terms that would indicate excluded material (paid standards, task descriptions): "
            + ("; ".join(hits) if hits else "none found") + "."]


def main() -> int:
    out = ["# Knowledge-base check", "",
           f"Generated by `scripts/check_knowledge_base.py` on {date.today().isoformat()}. "
           "Read-only comparison of `knowledge_base/` with the downloads in `_source/`.", ""]
    check_grc(out)
    check_appsec(out)
    check_scope(out)
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
