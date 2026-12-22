# CONCRETE RAG documents (all free) — checked 13 Dec 2026

Index: `results\rag\index\` (e5-small-v2 + FAISS, 220-word chunks / 40 overlap, one chunk set per page) —
**2,322 passages**. These documents belong ONLY to the concrete project (the steel project has its own).

| File | Title | Publisher / licence | Where it was downloaded | Passages |
|---|---|---|---|---|
| USACE_EM_1110-2-2002_Evaluation_and_Repair_of_Concrete_Structures.pdf | Evaluation and Repair of Concrete Structures, EM 1110-2-2002 (1995), 185 pages | US Army Corps of Engineers — US government work, public domain | https://www.damtoolbox.org/images/2/24/EM_1110-2-2002.pdf (ASDSO Dam Safety Toolbox copy; the DTIC copy refused automatic download) | 553 |
| USBR_Guide_to_Concrete_Repair_2015.pdf | Guide to Concrete Repair, 2nd ed. (2015), 390 pages | US Bureau of Reclamation — public domain | https://www.damtoolbox.org/images/4/40/GuideToConcreteRepair2015_Final.pdf (official page usbr.gov/tsc/techreferences/mands/manuals.html was not reachable from this network) | 667 |
| FEMA_306_Evaluation_of_Earthquake_Damaged_Concrete_and_Masonry_Wall_Buildings.pdf | FEMA 306 Basic Procedures Manual (1998), 270 pages | FEMA / Applied Technology Council — public | https://nehrpsearch.nist.gov/static/files/NIST/PB2001100763.pdf (NIST NEHRP library) | 644 |
| FHWA_Bridge_Inspectors_Reference_Manual_Vol1.pdf | Bridge Inspector's Reference Manual Vol. 1 (FHWA NHI 03-001, 2002), 826 pages — **only pages that mention "concrete" ≥ 3 times are indexed** | US Federal Highway Administration — public domain | https://rosap.ntl.bts.gov/view/dot/54492/dot_54492_DS1.pdf (US DOT National Transportation Library) | 358 |
| Wikipedia_Concrete_degradation.txt | Concrete degradation | Wikipedia, CC BY-SA 4.0 | Wikipedia API | 39 |
| Wikipedia_Alkali-silica_reaction.txt | Alkali–silica reaction | Wikipedia, CC BY-SA 4.0 | Wikipedia API | 37 |
| Wikipedia_Spall.txt | Spall | Wikipedia, CC BY-SA 4.0 | Wikipedia API | 14 |
| Wikipedia_Concrete_cover.txt | Concrete cover | Wikipedia, CC BY-SA 4.0 | Wikipedia API | 5 |
| Project_summary_notes_concrete.md | **Project summary notes** — the 12 short notes from the earlier concrete project (`knowledge_base.json`) | written by the earlier project author. They **cite** FEMA/ACI/ISO but are **NOT** those standards | `original_zip_files\web_app\knowledge_base.json` | 5 |

Not included: ACI and ISO standards (paid). The notes above only mention them by name.

Document groups used by the app: **causes** (USACE, USBR, FEMA 306, Wikipedia) and **inspection_repair**
(USACE, USBR, FHWA BIRM, FEMA 306, project summary notes).
