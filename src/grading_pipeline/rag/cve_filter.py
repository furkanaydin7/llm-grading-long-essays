"""CVE-scoped search space for retrieval (D6c).

The 26FS Application Security task lists six CVEs and assigns two to each
student. The retrieval query stays the criterion text (D6); what D6c changes
is the search space. Knowledge-base chunks that describe one CVE carry its
identifier, taken from the file name, and a chunk tagged with a CVE the
submission does not name is not searched. Untagged chunks (OWASP, CWE, NIST
and so on) are always searchable.

The same functions are used by the pipeline and by
``scripts/check_cve_mentions.py``, so the check measures exactly the rule
the pipeline applies.
"""
from __future__ import annotations

import re
from pathlib import Path

# Tolerates the separators that extraction and typing produce: hyphen,
# Unicode dashes (U+2010 to U+2015), underscore, space. Case-insensitive.
_SEP = r"[\s_\-\u2010-\u2015]*"
CVE_PATTERN = re.compile(rf"CVE{_SEP}(\d{{4}}){_SEP}(\d{{4,7}})", re.IGNORECASE)
_FILE_TAG = re.compile(r"^(CVE-\d{4}-\d{4,7})", re.IGNORECASE)


def extract_cve_ids(text: str) -> set[str]:
    """All CVE identifiers in a text, normalised to ``CVE-YYYY-NNNN``."""
    return {f"CVE-{year}-{number}" for year, number in CVE_PATTERN.findall(text)}


def cve_tag_for_file(path: Path) -> str | None:
    """CVE identifier a knowledge-base file is tagged with, or None.

    A file is tagged when its name begins with a CVE identifier, so the NVD
    entry (``CVE-2024-4577.md``) and a vendor advisory
    (``CVE-2024-4577_vendor-advisory.md``) carry the same tag.
    """
    match = _FILE_TAG.match(path.name)
    return match.group(1).upper() if match else None


def searchable_cves(
    submission_text: str, lab_description: str, kb_cves: set[str]
) -> tuple[set[str], str]:
    """CVE tags whose chunks may be searched for one submission, and why.

    Returns the set of searchable tags and an outcome label:

    ``restricted``  the submission names at least one CVE of the knowledge
                    base; only those are searchable.
    ``fallback``    the lab description lists CVEs of the knowledge base but
                    the submission names none; nothing is excluded.
    ``none``        the lab description lists none of them (for example
                    25FS Application Security) and the submission names none;
                    all CVE-tagged chunks are excluded, because they belong to
                    another cohort's task.
    """
    found = extract_cve_ids(submission_text) & kb_cves
    if found:
        return found, "restricted"
    if extract_cve_ids(lab_description) & kb_cves:
        return set(kb_cves), "fallback"
    return set(), "none"
