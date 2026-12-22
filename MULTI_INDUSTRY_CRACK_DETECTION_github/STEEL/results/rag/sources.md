# RAG documents and sources

All documents are free and publicly available. Stored in `rag_documents\`.

| File | Title | Publisher | Source | Chunks |
|---|---|---|---|---|
| `IAEA_Non_Destructive_Testing.pdf` | Non-destructive Testing (Training Course Series 26) | IAEA | https://www-pub.iaea.org/MTCD/Publications/PDF/TCS-26_web.pdf | 160 |
| `HSE_Best_Practice_NDT.pdf` | Best Practice for the Procurement and Conduct of Non-Destructive Testing | UK Health and Safety Executive | https://www.hse.gov.uk/comah/assets/docs/ndt2.pdf | 53 |
| `BIS_NDT_Metals_Brochure.pdf` | Non-Destructive Testing of Metals (brochure) | Bureau of Indian Standards | https://www.bis.gov.in/wp-content/uploads/2024/11/Brochure-Non-Destructive-Testing-of-Metals.pdf | 12 |
| `FHWA_Repair_Retrofit_Fatigue_Cracks_Steel_Bridges.pdf` | Manual for Repair and Retrofit of Fatigue Cracks in Steel Bridges (FHWA-IF-13-020) | US Federal Highway Administration | https://www.fhwa.dot.gov/bridge/steel/pubs/hif13020/hif13020.pdf | 229 |
| `FHWA_Fatigue_Fracture_Steel_Bridges_NHI-16-016.pdf` | Design and Evaluation of Steel Bridges for Fatigue and Fracture - Reference Manual (FHWA-NHI-16-016) | US Federal Highway Administration | https://www.fhwa.dot.gov/bridge/steel/pubs/nhi16016.pdf | 612 |
| `NIST_Monograph156_Stress_Corrosion_Cracking_Control.pdf` | Stress Corrosion Cracking Control Measures (NBS Monograph 156) | US NIST / NBS | https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph156.pdf | 280 |
| `NASA_SP-8082_Stress_Corrosion_Cracking_Metals.pdf` | Stress-Corrosion Cracking in Metals (NASA SP-8082) | NASA | https://ntrs.nasa.gov/api/citations/19720010278/downloads/19720010278.pdf | 62 |
| `Wikipedia_Welding_defect.txt` | Welding defect | Wikipedia (CC BY-SA 4.0) | https://en.wikipedia.org/wiki/Welding_defect | 14 |
| `Wikipedia_Fatigue_material.txt` | Fatigue (material) | Wikipedia (CC BY-SA 4.0) | https://en.wikipedia.org/wiki/Fatigue_(material) | 36 |
| `Wikipedia_Stress_corrosion_cracking.txt` | Stress corrosion cracking | Wikipedia (CC BY-SA 4.0) | https://en.wikipedia.org/wiki/Stress_corrosion_cracking | 11 |
| `Wikipedia_Hydrogen_embrittlement.txt` | Hydrogen embrittlement | Wikipedia (CC BY-SA 4.0) | https://en.wikipedia.org/wiki/Hydrogen_embrittlement | 19 |
| `ISO_17637_visual_testing.md` | ISO 17637:2016 — Visual Testing of Fusion-Welded Joints (project summary note) | International Organization for Standardization | https://www.iso.org/standard/67259.html | 1 |
| `ASTM_E709_magnetic_particle_testing.md` | ASTM E709-21 — Standard Guide for Magnetic Particle Testing (project summary note) | ASTM International | https://store.astm.org/standards/e709 | 1 |
| `ASTM_E165_liquid_penetrant_testing.md` | ASTM E165/E165M-23 — Liquid Penetrant Testing (project summary note) | ASTM International | https://store.astm.org/e0165_e0165m-23.html | 1 |

Embedding model: `intfloat/e5-small-v2` (CPU). Vector store: FAISS IndexFlatIP (cosine). Chunks: 220 words, 40 overlap, total 1491.

The 3 `.md` files are short summaries written in the earlier project notebook (cell 79); the full ISO/ASTM standards are paid and are NOT included.
