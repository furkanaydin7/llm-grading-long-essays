# Sources: Application Security knowledge base

Knowledge base for the RAG conditions of the Application Security lab (25FS and
26FS). Its composition follows the decision log entries of 2026-09-30
(Concrete sources of the knowledge bases) and 2026-10-01 (OWASP edition and
CWE selection). It contains publicly available external references only; task
descriptions, course material and solutions are excluded.

The retriever indexes the Markdown files listed below. Raw downloads are kept
in _source/ for provenance. Neither is versioned (see .gitignore); this file
is. Files whose names begin with a CVE identifier carry that identifier as a
retrieval tag (D6c) and are searched only for submissions that name the CVE;
all other files are searched for every submission. Criterion ids refer to
docs/rag_criteria.yaml.

## OWASP Top 10:2021

| Item | Value |
|---|---|
| Files | owasp_A01_2021-Broken_Access_Control.md to owasp_A10_2021-Server-Side_Request_Forgery_(SSRF).md (ten category pages) |
| Source | English category pages of the OWASP Top 10 repository, https://github.com/OWASP/Top10, branch master, path 2021/docs/en |
| Retrieved | 2026-10-02 |
| Supports | 25FS C01, C06; 26FS C07, C10 |
| Licence | Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) |

## NVD entries of the six CVEs listed in the 26FS task description

| CVE | Weaknesses named by the NVD |
|---|---|
| CVE-2024-21762 | CWE-787 |
| CVE-2024-23897 | CWE-22, CWE-27 |
| CVE-2024-4577 | CWE-78 |
| CVE-2024-9264 | CWE-77, CWE-94 |
| CVE-2026-20045 | CWE-94 |
| CVE-2026-25131 | CWE-862 |

| Item | Value |
|---|---|
| Files | CVE-<id>.md, rendered by scripts/fetch_nvd_entries.py; raw API responses in _source/CVE-<id>.nvd.json |
| Source | NVD CVE API 2.0, https://services.nvd.nist.gov/rest/json/cves/2.0 |
| Retrieved | 2026-10-02 |
| Supports | 26FS C02, C03, C04, C05 |
| Licence | Work of the US government (NIST), not subject to copyright in the United States |

## CWE entries

Selection (decision of 2026-10-01): the weaknesses named in the NVD entries
above, and one entry for each weakness that the task descriptions name as a
focus for Part B: Injection (CWE-74), SQL Injection (CWE-89), Command
Injection (CWE-78), Broken Authentication (CWE-287), Broken Access Control
(CWE-284) and Sensitive Data Exposure (CWE-200). Twelve entries in total:
CWE-22, 27, 74, 77, 78, 89, 94, 200, 284, 287, 787 and 862.

| Item | Value |
|---|---|
| Files | CWE-<id>.md, rendered by scripts/fetch_cwe_entries.py (description, extended description, consequences, mitigations) |
| Source | MITRE CWE catalogue, version 4.20 of 2026-04-30, https://cwe.mitre.org/data/xml/cwec_latest.xml.zip\; archive kept in _source/ |
| Retrieved | 2026-10-02 |
| Supports | 25FS C07; 26FS C04, C07 |
| Licence | CWE Terms of Use (MITRE): use, copying and distribution permitted with attribution |

## Vendor advisories

Selection rule: the reference that the NVD entry tags as Vendor Advisory.
CVE-2024-4577 has no such tag; for it, the security advisory published by the
PHP project among the NVD references is used. The Jenkins advisory covers
several Jenkins vulnerabilities besides SECURITY-3314 (CVE-2024-23897) and is
kept whole, since it is the tagged document.

| CVE | Advisory |
|---|---|
| CVE-2024-21762 | Fortinet PSIRT FG-IR-24-015, https://fortiguard.com/psirt/FG-IR-24-015 |
| CVE-2024-23897 | Jenkins Security Advisory 2024-01-24, SECURITY-3314, https://www.jenkins.io/security/advisory/2024-01-24/\#SECURITY-3314 |
| CVE-2024-4577 | PHP project, GHSA-3qgc-jrrr-25jv, https://github.com/php/php-src/security/advisories/GHSA-3qgc-jrrr-25jv |
| CVE-2024-9264 | Grafana Labs security advisory, https://grafana.com/security/security-advisories/cve-2024-9264/ |
| CVE-2026-20045 | Cisco Security Advisory cisco-sa-voice-rce-mORhqY4b, https://sec.cloudapps.cisco.com/security/center/content/CiscoSecurityAdvisory/cisco-sa-voice-rce-mORhqY4b |
| CVE-2026-25131 | OpenEMR, GHSA-6h2m-4ppf-ph4j, https://github.com/openemr/openemr/security/advisories/GHSA-6h2m-4ppf-ph4j |

| Item | Value |
|---|---|
| Files | CVE-<id>_vendor-advisory.md, main text extracted from the advisory page by scripts/fetch_advisory_text.py; page HTML in _source/ |
| Retrieved | 2026-10-03 |
| Supports | 26FS C05 |
| Licence | Copyright of the respective vendor; kept locally for this research and not redistributed |
