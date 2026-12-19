# Sources: GRC knowledge base

Knowledge base for the RAG conditions of the GRC lab (25FS and 26FS). It
contains publicly available external references only (decision log,
2026-09-30, Concrete sources of the knowledge bases). Task descriptions,
course material and paid standards (ISO 27001, COBIT) are excluded.

The retriever indexes the text files listed below (`*.md`). The original
downloads are kept in `_source/` for provenance. Neither is versioned
(see `.gitignore`); this file is.

| Text file | Document | Publisher and version | URL | Retrieved | Supports | Licence |
|---|---|---|---|---|---|---|
| `nist_csf_2.0.md` | The NIST Cybersecurity Framework (CSF) 2.0, NIST CSWP 29 | National Institute of Standards and Technology, 26 February 2024 | https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf | 2026-10-01 | 25FS C01, C02, C04 (Implementation Tiers); 26FS C04, C08, C09 | Work of the US government, not subject to copyright in the United States |
| `nfadp.md` | Federal Act on Data Protection (FADP), SR 235.1, of 25 September 2020 | Swiss Confederation (Fedlex); consolidated version in force on the retrieval date; English translation, English is not an official language of the Confederation | https://www.fedlex.admin.ch/eli/cc/2022/491/en | 2026-10-01 | 26FS C03, C04 | Enactments are not protected by copyright (Art. 5 para. 1 let. a Copyright Act, SR 231.1) |
| `ncsc_healthcare_2022.md` | Recommendations on cybersecurity in the healthcare sector, v1.0 | National Cyber Security Centre NCSC/GovCERT (now Federal Office for Cyber Security, BACS), 24 May 2022, published 28 July 2022, TLP:WHITE | https://www.bacs.admin.ch/en/empf-gs-en | 2026-10-01 | 25FS C02; 26FS C04 | TLP:WHITE, distribution not restricted |

Criterion ids refer to `docs/rag_criteria.yaml`.

Of `nist_csf_2.0.md`, only Appendix A (CSF Core) and Appendix B (CSF Tiers) of NIST CSWP 29 are indexed, from the heading "Appendix A. CSF Core" up to the heading "Appendix C. Glossary" (`INDEXED_SECTIONS` in `rag/kb_text.py`; decision log, 2026-10-08, GRC knowledge base restricted to the CSF 2.0 Core and Tiers). The download in `_source/` is the complete document. The retriever splits the file at the heading "Appendix B. CSF Tiers" before chunking: chunks of Appendix A have the source type `nist_csf`, chunks of Appendix B the source type `nist_csf_tiers` (`PART_TYPES` in `rag/retriever.py`; P7, round 2, in `docs/pilot_decisions.md`). The file itself is not split.
