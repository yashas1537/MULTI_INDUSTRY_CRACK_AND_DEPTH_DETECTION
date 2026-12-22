# RESOURCES — everything this project uses (datasets, models, software, documents)

**Project:** MULTI_INDUSTRY_CRACK_DETECTION (STEEL + CONCRETE + SOLAR apps) — **study / research use only, non-commercial.**
**Last updated:** 14 Dec 2026 (final for this round). **STEEL APP = experiment7** (conf 0.25, quick fix ON) ·
**CONCRETE APP = concrete4** (conf 0.05, quick fix OFF) — both switched with the user's OK ·
**SOLAR APP = solar2** (YOLO11s detection, 6 classes, conf 0.20; switched from solar1 with the user's OK on 14 Dec 2026;
solar1 and solar3 kept as fall-backs). **Roboflow rule:** Roboflow datasets may be used for **SOLAR only**, and only with
licence CC BY 4.0 or Public Domain (user, 14 Dec 2026) — never for STEEL or CONCRETE.
**Where:** master copy `D:\MULTI_INDUSTRY_CRACK_DETECTION\RESOURCES.md`; identical copies in `STEEL\`, `CONCRETE\` and `SOLAR\`.
Update this file every time a dataset, model, document or library is added or changed.
Related: `README.md` (overview, scores, how to start), `USER_GUIDE.md/.docx/.pdf` (1–2 page quick start),
`USER_MANUAL.md/.docx/.pdf` (full manual with screenshots: setup, use, settings, problems, limitations, backups; 16 Dec 2026),
`WORK_RECORD.md/.docx/.pdf` (everything done in the project, by date; a new entry after every job; 16 Dec 2026),
`PROJECT_SUMMARY.md/.docx/.pdf` (college report summary), `CLEANUP_LOG_2026-12-16.md` (what the 16 Dec cleanup deleted),
section 9 below (known limitations). Backups: `STEEL\BACKUPS\STEEL_FULL_BACKUP_2026-12-14.zip` (SHA-256 690A3E49…9198), `CONCRETE_FULL_BACKUP_2026-12-14.zip`
(C34B1DA9…123A), `DOCS_UPDATE_2026-12-14.zip` (updated guides/notes, SHA-256 6E8C39D1…AB02).
`SOLAR_FULL_BACKUP_2026-12-14.zip` (SOLAR code, results, docs, solar1 checkpoint; 261 files, 144.1 MB; SHA-256 D6F68BA8…E723).
`SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip` (FINAL: SOLAR with solar1–3 checkpoints, results, docs, PROJECT_SUMMARY; 447 files, 275.1 MB; SHA-256 E956AFD5…92D1). `DOCS_FINAL_2026-12-14.zip` = README, RESOURCES, USER_GUIDE ×3, PROJECT_SUMMARY ×3, all CLAUDE.md files (its SHA-256 is in `SOLAR\CLAUDE.md`). `STEEL\BACKUPS\DOCS_FINAL_2_2026-12-17.zip`: 54 files, 22.7 MB, integrity OK, SHA-256 `BBD407438CFFAA15146AC4404B9509E82772CE9EF7700580D3966632714C4615` (README, RESOURCES, USER_GUIDE/USER_MANUAL/WORK_RECORD/PROJECT_SUMMARY ×3, cleanup log, 3 CLAUDE.md, 36 manual screenshots; made before this line was added).
Old copies: `E:\STEEL_CRACK_AI` (pendrive, 8.66 GB) — user said YES to delete it on 14 Dec 2026, but Claude's tool
blocked the removal of that path, so it is NOT deleted yet (the user deletes it by hand).
`D:\STEEL_CRACK_AI_backup_before_restructure` (0.6 GB) — kept (user's decision).
**Cleanup 16 Dec 2026** (user's YES; full list `CLEANUP_LOG_2026-12-16.md`): deleted `yolo11.zip` (copy of the v9 zip), the second copy
of the 6rainstorm zip in `roboflow_new_download` (the user's copy in `user_solar_download` kept), the unused first solar2 build
`SOLAR\models_data\yolo_solar2` + `datasets\dfs_extract\train` (mosaics), `datasets\pvfaults_extract` (raw zip kept), the speed test
`runs\t_solar2`, CONCRETE/SOLAR `app_data\tmp` contents, 13 `__pycache__` folders, old `SOLAR\docs\USER_GUIDE.before_solar_*` drafts,
10 same-content copies in `STEEL\restored_from_backups` and 9 empty log files. All models, BACKUPS and raw downloads kept.
STEEL `app_data\tmp` not emptied (the STEEL app was running). D: free 103.8 → 106.4 GB.

Status words: **USED** = in training, testing or the apps · **TEST ONLY** = never used for training ·
**CHECKED, NOT YET USED** = downloaded and checked, waiting for a later round · **SKIPPED** = not used (reason given).
Checksums: SHA-256 unless marked MD5. "Official" = the checksum published by the data host; "ours" = computed here.

---

## 1. Steel datasets

| Name | Used for | Official link | Licence | Version / file | Checksum | Downloaded | Status | How to cite |
|---|---|---|---|---|---|---|---|---|
| **Steelcrack** (from the BGCrack paper) — our `STEEL\DATASET` (Train 3,300 / Validation 525 / Test 530, 512×512, masks + edges) | Steel | https://github.com/hzlbbfrog/Civil-dataset (download links to Google Drive / OneDrive there); paper code https://github.com/hzlbbfrog/BGCrack | Repository: **Apache-2.0**. No separate data licence; authors: "You are very welcome to use and cite our datasets!" Some images come from the 1st International Project Competition for SHM (IPC-SHM) | release 2024-02-29; restored from the user's backup `STEEL_CRACK_AI_DATASET_BACKUP.zip` | file counts verified (4,355 × images / masks / edges) | before Nov 2026 (earlier project); restored 11 Dec 2026 | **USED** (train/val/test of every steel model) | He Z., Chen W., Zhang J., Wang Y.-H. (2024). *Crack segmentation on steel structures using boundary guidance model.* Automation in Construction 162, 105354. doi:10.1016/j.autcon.2024.105354 |
| **CSB — Cracks in Steel Bridges** | Steel | https://data.4tu.nl/datasets/6162a9b6-2a20-4600-8207-e9dcd53a264a | **CC BY-NC-ND 4.0** (non-commercial; no redistribution of changed data) | Version 3 (2024-12-05); `CSB_dataset.rar` 10,218,410,544 bytes | MD5 `4913d09082b319c2a30c161d6cd0049f` (official, matched) | 12–13 Dec 2026 | **USED**: 512 patch set `512_512/50_50` (experiment5–7) + "entire images" as zoomed-out pieces (experiment7) + full photos as test set `csb_full` | Kompanets A., Leonetti D., Duits R., Snijder B. (2024). *Cracks in Steel Bridges (CSB) dataset*, Version 3, 4TU.ResearchData. doi:10.4121/6162a9b6-2a20-4600-8207-e9dcd53a264a.v3 — related paper: *Loss function inversion for improved crack segmentation in steel bridges using a CNN framework*, doi:10.1016/j.autcon.2024.105896 |
| **BAM "Semantic Segmentation for Hot Cracking"** (weld microscope, 50×/100×) | Steel | https://zenodo.org/records/16919145 | **CC BY 4.0** | v1 (2025-08-31); `segmented.zip` 11.4 GB | MD5 `842a4ca416ad0289ac9854510fc772a1` (official, matched) | 12 Dec 2026 (raw zip deleted 13 Dec with the user's YES; converted tiles kept) | **USED** (experiment5–7; test set "zenodo") | Liepold P., Kromm A., Kannengiesser T. (2025). *Semantic Segmentation for Hot Cracking* [dataset], BAM, Zenodo. doi:10.5281/zenodo.16919145 |
| Roboflow "welding crack" (282 img), "Steel Reuse cracks" (131 img) | Steel | universe.roboflow.com | CC BY 4.0 (as listed) | — | — | never downloaded | **SKIPPED** — the user decided: no Roboflow data | — |

## 2. Concrete datasets

| Name | Used for | Official link | Licence | Version / file | Checksum | Downloaded | Status | How to cite |
|---|---|---|---|---|---|---|---|---|
| **CrackSeg9k** — only the concrete-wall parts **Rissbilder, Volker, noncrack** | Concrete | Harvard Dataverse doi:10.7910/DVN/EGIEBY | **CC0 1.0** (checked on Dataverse 13 Dec 2026) | `Final-Dataset-Vol1.zip` 1,545,242,194 B, `Final-Dataset-Vol2.zip` 1,257,422,563 B | ours: Vol1 `A3F2F7C1C527837103B906F222CE495D187AB294389805532D14D4CEDD56FF44`, Vol2 `9DFBD2407B8526D4A09A044250260D2DE8432265A125D0C3AB55C88F90AF73F1` (MD5 matched Dataverse 13 Dec) | 13 Dec 2026 | **USED** (concrete1–4; train listed twice in concrete4; test set "crackseg9k") | Kulkarni S., Singh S., Balakrishnan D., Sharma S., Devunuri S., Korlapati S.C.R. (2022). *CrackSeg9k: A Collection and Benchmark for Crack Segmentation Datasets and Frameworks.* arXiv:2208.13054 (ECCV 2022 workshops) |
| CrackSeg9k — other parts (CRACK500, GAPs, CFD, CrackTree, DeepCrack, Ceramic, Masonry …) | — | same | CC0 1.0 | same zips | — | — | **SKIPPED** (roads / other materials; first concrete round used concrete walls only) | — |
| **Özgenel Concrete Crack Segmentation Dataset** (458 hi-res photos + BW masks) | Concrete | https://data.mendeley.com/datasets/jwsn7tfbrp/1 | **CC BY 4.0** | v1; `concreteCrackSegmentationDataset.rar` 745,914,150 B | ours `1B8458AB6F84DC5086E9AF8579E2CABCCD3D209DF97B46622096A4C105D5A6B2` (matched the Mendeley value) | 13 Dec 2026 (by hand) | **USED** (concrete2–4; test sets "ozgenel_tiles", "ozgenel_full") | Özgenel Ç.F. (2019). *Concrete Crack Segmentation Dataset*, Mendeley Data v1. doi:10.17632/jwsn7tfbrp.1 |
| **DeepCrack** (537 photos 544×384, binary labels; many WIDE cracks) | Concrete | https://github.com/yhlleo/DeepCrack | **Non-commercial research and educational use only** ("Their use is RESTRICTED to non-commercial research and educational purposes") — no named licence | `DeepCrack-master.zip` 73,547,499 B (contains `dataset/DeepCrack.zip`) | ours `1B9BA2D987FDEE010B081D89BD787F865C045A4BF007E27B6F45880BC841C082` (GitHub gives none) | 14 Dec 2026 (by the user) | **USED** (concrete3–4: train 239 / val 49 / test 237; 12 train photos sharing a group with test dropped, 1 near-duplicate dropped) | Liu Y., Yao J., Lu X., Xie R., Li L. (2019). *DeepCrack: A deep hierarchical feature learning architecture for crack segmentation.* Neurocomputing 338, 139–153. doi:10.1016/j.neucom.2019.01.036 |
| **SUT-Crack** (130 asphalt photos 3024×4032 with segmentation masks; also classification/detection parts) | Concrete (pavement) | https://data.mendeley.com/datasets/gsbmknrhkv/6 | **CC BY 4.0** | v6; `SUT-Crack.zip` 1,035,765,619 B | `5AAAD26CAE6E13E6CDD4C2CBA6093B4DCCE5F8FAFF744B7B698A9CAB4DB7D914` (official, matched) | 14 Dec 2026 (by the user) | **USED** (concrete3–4: only `1-Segmentation`, train 90 / val 20 / test 20 photos, split in blocks of 5 numbers) | Sabouri M., Sepidbar A. (2023). *SUT-Crack*, Mendeley Data v6. doi:10.17632/gsbmknrhkv.6 |
| **DamSegment** (concrete dam, 1,500 images 640×640, Easy/Medium/Hard; class 0 = crack, 1 = spalling) | Concrete | https://data.mendeley.com/datasets/z5z6gtt5t4/1 | **CC BY 4.0** | v1; `Damage Segmentaion.zip` (sic) 115,355,010 B | `D87849A70D7A2E280E49D3687D89A5850902804554A35D779C941EA71FFCFF1A` (official, matched) | 14 Dec 2026 (by the user, browser) | **USED** (concrete4, crack class only; 57 pictures without crack label skipped; split 70/15/15 by near-identical groups → train 1,005 / val 218 / test 217; 3 train pictures dropped as near-duplicates of val/test) | Gharehbaghi V., Bennett C.R., Lequesne R., Zhao H., Li J. (2025). *DamSegment*, Mendeley Data v1. doi:10.17632/z5z6gtt5t4.1 |
| DamSegment — "Damage Classification.zip", "Damage Detection.zip" | — | same | CC BY 4.0 | official SHA-256 `d3d68e55…449c` / `24235671…a1a9` (matched inside the "Download All" zip) | — | 14 Dec 2026, deleted afterwards (not needed) | **SKIPPED** (not segmentation) | — |
| **RC1841** — Reinforced concrete structure segmentation dataset 1841 (1,841 images, 97 sizes; LabelMe polygons) | Concrete | https://data.mendeley.com/datasets/yfhwfcrfmk/1 | **CC BY 4.0** ("freely available for academic and research purposes") | v1; `imagedata.zip` 148,166,434 B, `labeldata.zip` 1,895,938 B | `EC7FFC8D2A72A5DBAD1C5FC202ECC59B8FEAF0C024ABAC27FDE9F52841059F01`, `91B990448ACC2CFB353C3C221114F9C3F65F2573847710278106B64591788156` (official, matched) | 14 Dec 2026 (by the user, browser) | **USED WITH STRICT FILTERS** (concrete4, crack class only): dropped 812 without crack label, all 590 227×227 crops, 53 near-duplicates of existing data, 4 with crack label > 30 % of the picture, 3 near-duplicates of DamSegment/MDMCS, 12 train pictures near val/test → train 255 / val 49 / test 63. Warning: contains copies of Özgenel (33), DeepCrack (12), CrackSeg9k (8) and MDMCS (46) pictures; 590 images are 227×227 crops | Wang J., Ueda T. (2025). *Automatic damage detection and segmentation using deep learning algorithms in reinforced concrete structure inspections.* Structural Concrete 26(5), 5511–5534; Wang J., Wang Z., Wang Y., Li Z. (2025). *Automated multi-type damage detection framework in reinforced concrete structures via data augmentation and deep segmentation networks.* J. Civil Structural Health Monitoring 15(8), 3861–3884; dataset doi:10.17632/yfhwfcrfmk.1 |
| **MDMCS** — `HRCDS.zip` (1,200 images 1080×720; crack / spalling / corrosion / exposed rebar; authors' train 1000 / val 100 / test 100) | Concrete | https://data.mendeley.com/datasets/6x4dzzrs2h/2 | **CC BY 4.0** | v2; `HRCDS.zip` 204,919,973 B | `0582F706A8D3D419F76021EE83A58E80A91C2B56BB4681E43A9089F0756E1BF5` (official, matched) | 14 Dec 2026 (by the user, browser) | **USED** (concrete4, crack class only; the 998 pictures without crack label, e.g. spalling-only, skipped; authors' split → train 175 / val 15 / test 12; plus zoomed-in quarter pieces) | Guo P., Bao Y. (2025). *MDMCS: A Benchmark Dataset for Multi-Damage Monitoring of Concrete Structures*, Mendeley Data v2. doi:10.17632/6x4dzzrs2h.2 |
| **CRACK500** bundle "pavement crack datasets" (also GAPs384, CFD, CrackTree200, AEL) | — | https://github.com/fyangneil/pavement-crack-detection (Google Drive link there) | **No licence stated** (README only says "please cite the corresponding papers") | `pavement crack datasets-20210103T153625Z-001.zip` 1,980,983,618 B | ours `2A75847F15A4384CA37FE1B0B0CB70FB50189354638B6590D2331E5284F6B075` | 14 Dec 2026 (by the user) | **SKIPPED** — licence unclear (project rule). Kept on disk until the user decides | CRACK500: Zhang L. et al. (2016) *Road crack detection using deep convolutional neural network*, ICIP; Yang F. et al. (2019) *Feature Pyramid and Hierarchical Boosting Network for Pavement Crack Detection*, IEEE T-ITS |
| S2DS | — | — | — | — | — | not downloaded | **SKIPPED** (user's choice, 13 Dec) | — |
| The user's old concrete project zip (`CONCRETE\original_zip_files\`) | — | — | — | `ezyZip_original_copy.zip` | — | — | **SKIPPED** — simulated detection, hard-coded depth, synthetic samples (see `README_NOT_USED.md`); only its 12 notes are reused as "project summary notes" in RAG | — |
| **big_crack_examples\concrete** (6 internet photos of wide outdoor cracks) | Concrete | provided by the user | unknown (internet images) | 6 files (.webp/.jpg) | — | 14 Dec 2026 | **TEST ONLY** — never used for training; no masks, so only before/after pictures | — |

## 2b. Solar datasets

| Name | Used for | Official link | Licence | Version / file | Checksum | Downloaded | Status | How to cite |
|---|---|---|---|---|---|---|---|---|
| **User's own solar dataset** "Solar Panel Dataset - 6rainstorm" (2,188 pictures 640×640 stretched; 6 classes Bird Drop, Defective, Dusty, Non Defective, Physical Damage, Snow; 9,846 boxes + 234 polygons) | Solar | https://universe.roboflow.com/6rianstorm/solar-panel-dataset-6rainstorm/dataset/1 | **CC BY 4.0** (Roboflow). The user provided this dataset themselves (first Roboflow exception); since 14 Dec 2026 the Roboflow rule for SOLAR allows CC BY 4.0 / Public Domain sets (rows below) | v1, `Solar Panel Dataset - 6rainstorm.v1i.yolov11.zip` 156,889,680 B (COPY in `SOLAR\models_data\datasets\user_solar_download\`; the Downloads copy left alone) | ours `090ED4EF00AB5DBE5656FD8A983D1AD9A059DFF6DF621A27C7925257519B1753` (copy = source) | 14 Dec 2026 (from the user) | **USED** (solar1). ~30 % of original valid/test were near-copies of train → **re-split** by dHash groups (≤ 20 bits) 70/15/15: train 1,531 / val 329 / test 328 (1,615 groups; 0 train pictures near val/test). Polygons turned into boxes. Same split kept for solar2/solar3; 254 solar1 train pictures that are flipped/rotated copies of val/test pictures are left out of solar2/solar3 training | 6rianstorm (2024). *Solar Panel Dataset - 6rainstorm* v1, Roboflow Universe |
| **Detection for defects in solar panels** (defects-kgig6) — 6 classes bird-drop, clean, dusty, electrical-damage, physical-damage, snow-covered | Solar | https://universe.roboflow.com/defects-kgig6/detection-for-defects-in-solar-panels | **CC BY 4.0** (README.dataset.txt) | **v10**, `Detection for defects in solar panels.v10i.yolov11.zip` 878,140,991 B, 14,026 pictures | ours `C160EA5B2DD19CAAB42F9539E3D8E5B3A14E87B0D80093697EC57B58CB9ACE10` | 14 Dec 2026 (by the user, browser) | **USED (only 1,400 single photos)**: its 12,626 train pictures are uploaded 4-tile mosaics of zoomed crops → NOT used; valid+test single photos re-split → train 1,124 / val 136 / test 140 (`test_dfs`) | defects-kgig6 (2023). *Detection for defects in solar panels* v10, Roboflow Universe |
| same project, v7 / v9 (`yolo11.zip` was an identical copy of v9 — deleted 16 Dec 2026 with the user's YES; v9 kept) | — | same | CC BY 4.0 | v7 789,436,168 B; v9 790,418,327 B | v7 `94CB18D5B5A5…`, v9 `EB4F297824E0…` | 14 Dec 2026 | **SKIPPED** (older versions of the same pictures) | — |
| **Solar Panel Fault Dataset** (yolo-fisdp) — Bird Drop, Defective, Dust/Dusty, Non Defective, Physical Damage, Snow | Solar | https://universe.roboflow.com/yolo-fisdp/solar-panel-fault-dataset-nzzte | **CC BY 4.0** | v1, 202,709,696 B, 2,763 pictures | ours `1F7C877B149D946E4D43B5CB68CE53679788EF536C68F8B398ECED109A9E058E` | 14 Dec 2026 | **USED**: 865 dropped as near-copies of solar1 val/test, 504 as copies of solar1 train → train 1,116 / val 139 / test 139 (`test_fault`) | yolo-fisdp (2025). *Solar Panel Fault Dataset* v1, Roboflow Universe |
| **Solar Panel Cracks** (ali-rwfnz) — class `cassure` (= broken) → Physical Damage | Solar | https://universe.roboflow.com/ali-rwfnz/solar-panel-cracks | **CC BY 4.0** | v1, 43,680,786 B, 459 pictures (3 augmented versions each) | ours `4666E3D5E0191ABB981025B9456F7D8B192D68C8510C4EAA873D1EE45AC7156D` | 14 Dec 2026 | **USED**: 54 + 54 dropped as copies of solar1 val/test / train, 99 without usable label → train 204 / val 24 / test 24 (`test_cracks`) | ali-rwfnz (2025). *Solar Panel Cracks* v1, Roboflow Universe |
| **Bird Drop Detection** (research-smnje) — only class bird-drop used (ground, solar-panel, water ignored) | Solar | https://universe.roboflow.com/research-smnje/bird-drop-detection-aiuff | **CC BY 4.0** | v1, 21,978,737 B, 240 pictures | ours `FA03DB13B97EC6C7B29D29FBF3CE3CC5A047B059F75DAC0DF97189852CB64F71` | 14 Dec 2026 | **USED**: 24 without bird-drop label dropped → train 173 / val 22 / test 21 (`test_birddrop`) | research-smnje (2024). *Bird Drop Detection* v1, Roboflow Universe |
| **Solar Panel Damage Detection** (solar-panel-damage-classification-crto7) | Solar | https://universe.roboflow.com/solar-panel-damage-classification-crto7/solar-panel-damage-detection-7o9c4 | **CC BY 4.0** | v4, 6,776,290 B, 87 pictures (v3 = same pictures, not used) | ours v4 `8440D81D4FEC91D7495E73D39B10B7E8BDFFE6B979C4FC18034C081A1823DCA0` | 14 Dec 2026 | **USED (5 pictures)**: 42 copies of solar1 val/test + 40 of solar1 train dropped → train 5 | solar-panel-damage-classification (2024). *Solar Panel Damage Detection* v4, Roboflow Universe |
| **pv_faults_yolo** (superfly) | Solar | https://universe.roboflow.com/superfly/pv_faults_yolo | **CC BY 4.0** | v1, 123,548,507 B, 1,682 pictures | ours `24452511D26FCFDE38D91F46A936A7A282677F309A86BEDBA1759C59D3E9EDAC` | 14 Dec 2026 | **NOTHING USED**: all 1,682 are copies of the user's set (992 of solar1 val/test, 690 of train) | superfly (2025). *pv_faults_yolo* v1, Roboflow Universe |
| Kaggle "PV Panel Defect Dataset" (alicjalena), SolarFCD (CC BY 4.0, but one source licence unknown), Zenodo 16420123 (thermal), Zenodo 19880941 (EL, 6.7 GB, no boxes), aerial soiling set (page 404) | — | see `SOLAR\CLAUDE.md` | mixed / unclear | — | — | not downloaded | **SKIPPED** (one label per picture, no boxes; thermal/EL; or licence unclear) | — |

**solar2 data** (`SOLAR\pipeline\make_solar2_dataset.py` → `SOLAR\models_data\yolo_solar2_clean\`): near-copies grouped with dHash ≤ 20 of 256 bits on the original AND 5 flipped/rotated versions + the same Roboflow source name; every new picture near ANY solar1 val/test picture dropped; 0 train pictures near any val/test picture afterwards. "Electrical Damage" had only 28 boxes (once per source picture) after duplicate removal (< 300) → mapped to Defective. Bird Drop and Snow train pictures listed twice. Old test (328) unchanged.
| MultiSolSegment (Sandia, EL, masks incl. cracks) | — | https://www.osti.gov/biblio/2587738 | not stated | — | — | not downloaded (download 404) | **SKIPPED** (licence unclear) | — |
| LBNL "Benchmark for Crack Segmentation in EL Images" | — | https://www.osti.gov/biblio/1871275 | not stated | — | — | not downloaded | **SKIPPED** (licence unclear) | — |
| BenchmarkELimages (Pratt et al.) | — | https://github.com/TheMakiran/BenchmarkELimages | none | — | — | not downloaded | **SKIPPED** (no licence) | — |
| ELPV (EL cell images, defect probability) | — | https://github.com/zae-bayern/elpv-dataset | images CC BY-NC-SA 4.0 | — | — | not downloaded | **SKIPPED** for now (EL camera, class only — offered to the user) | Buerhop-Lutz C. et al. (2018); Deitsch S. et al. (2019) |
| RaptorMaps InfraredSolarModules (IR 24×40, 12 classes) | — | https://github.com/RaptorMaps/InfraredSolarModules | MIT | — | — | not downloaded | **SKIPPED** for now (thermal, class only — offered) | Millendorf M. et al. (2020) |
| Zenodo 20860870 sUAS IR PV fault classification | — | https://zenodo.org/records/20860870 | CC BY 4.0 | 4.0 MB zip, MD5 9f8a4dc88a5e1474cdd30697079286bf (page) | — | not downloaded | **SKIPPED** for now (thermal crops, class only — offered) | — |
| PVF-10, DTU drone IR, SolarFCD, Melbourne soiling, arXiv 2509.05348 | — | see `SOLAR\CLAUDE.md` section 2 | not found / page blocked | — | — | not downloaded | **SKIPPED** (licence unclear) | — |

No free RGB solar dataset with crack **masks** and a clear licence was found → no solar segmentation model (solar_seg1) was trained.

## 3. AI models (pre-trained, from other people)

| Name | Used for | Official link | Licence | Version / file | Checksum | Downloaded | Status | How to cite |
|---|---|---|---|---|---|---|---|---|
| **Ultralytics YOLO11-seg** (n = protected model's base, s = experiment3+ base) | Both | https://github.com/ultralytics/ultralytics | **AGPL-3.0** (free for open/research use; commercial use would need an Ultralytics licence) | `yolo11s-seg.pt` (COCO) | ours `1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3` | 12 Dec 2026 | **USED** | Jocher G., Qiu J. (2024). *Ultralytics YOLO11*, https://github.com/ultralytics/ultralytics |
| **Apple Depth Pro** (code in `PROJECT\…\models\depth\ml-depth-pro`, weights `models\depth_pro.pt`) | Both | https://github.com/apple/ml-depth-pro | **Apple sample-code licence** (LICENSE file; README: weights under the same terms) | `depth_pro.pt` 1,904,446,787 B | ours `3EB35CA68168AD3D14CB150F8947A4EDF85589941661FDB2686259C80685C0CE` (= `BACKUPS\depth_pro.pt`) | from the user's backup (file date 24 Nov 2026) | **USED** — camera-to-surface distance only, NOT crack depth | Bochkovskii A. et al. (2024). *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.* arXiv:2410.02073 |
| **Qwen3-VL-2B-Instruct** (4-bit NF4, local 8-shard copy `models\Qwen3-VL-2B-Instruct-sharded`) | Both | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct | **Apache-2.0** | Hugging Face snapshot, re-saved as 8 × ~500 MB shards | — | 11 Dec 2026 | **USED** (picture description + RAG answers) | Qwen Team (2025). *Qwen3-VL*, https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct |
| **intfloat/e5-small-v2** | Both | https://huggingface.co/intfloat/e5-small-v2 | **MIT** | snapshot `ffb93f3bd4047442299a41ebb6fa998a38507c52` | — | 11 Dec 2026 | **USED** (RAG embeddings, CPU) | Wang L. et al. (2022). *Text Embeddings by Weakly-Supervised Contrastive Pre-training.* arXiv:2212.03533 |
| **Ultralytics YOLO11s (detection, COCO)** `SOLAR\models_data\pretrained\yolo11s.pt` | Solar | https://github.com/ultralytics/assets/releases (v8.4.0) | AGPL-3.0 | 19,313,732 B | ours `85A76FE86DD8AFE384648546B56A7A78580C7CB7B404FC595F97969322D502D5` | 14 Dec 2026 | **USED** (start of solar1; solar2 started from a copy of solar1, solar3 from a copy of solar2) | Jocher G., Qiu J. (2024). *Ultralytics YOLO11* |
| Qwen2.5-VL-3B (earlier Colab notebook) | — | — | Qwen licence | — | — | — | **SKIPPED** (replaced by Qwen3-VL-2B, fits 4 GB GPU) | — |
| YOLO11m-seg | — | — | AGPL-3.0 | — | — | — | **SKIPPED** (needs 5.4 GB GPU > 4 GB) | — |

## 4. Our trained models

STEEL and CONCRETE models are YOLO segmentation models with one class `crack`; the SOLAR model is a YOLO detection model (boxes, 6 classes). Pixel scores are on each project's own Test sets (see
`results\model_comparison.md`, `results\domain_comparison.md`, `results\compare_exp7\`, `results\model_comparison\`).

| Model | SHA-256 | Started from | Training data | App use (14 Dec 2026) |
|---|---|---|---|---|
| **experiment1 best (protected)** `STEEL\PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\experiment1_best_protected.pt` | `D364B99E80B7EF0ADF7E0EDE3618F732EB6DC88BC0DEEE9DE63023268738E206` | YOLO11n-seg | Steelcrack Train (earlier Colab work) | not used; **read-only, never change** (`experiment2\start_copy_of_experiment1_best.pt` is an identical copy) |
| experiment1 last (protected) | `E4BA6EB683E32314BDE9F7DAC0517D6080BEB923C7D542F8F61E1D757CD2A1EA` | — | — | read-only |
| experiment2 | `E873EE01EDF1A2A7B1A6C2E9AD20AA114A286F098A098963BF6B661708996D03` | protected best | Steelcrack Train/Val, 20 epochs | not used |
| experiment3 | `AD20F22BEB4609A4ED9A8D9A48E204121DA05D51C4DADC0D2B15A631EE8E5A22` | YOLO11s-seg COCO | Steelcrack, 640 px, 50 epochs | not used |
| experiment4 | `F6807B57DCA2D055CA48F6FF706F60611DA7C36F8788B218B90F421133D02235` | experiment3 | Steelcrack, 800 px, 20 epochs | not used |
| experiment5 | `69D4C66C558E4917FD308B1159593EE472E297F30BC039D8BA6F6D3D962943C4` | experiment4 | Steelcrack + Zenodo weld tiles + CSB 512 patches, 25 epochs | not used |
| experiment6 | `F19DAD3C34A26A0D995965E24F9E5EBCC800D9C690870E30255BC213DAE394D8` | experiment5 | same + Steelcrack Train twice, 10 epochs | steel app until 14 Dec; now the fall-back (`config.json.before_quickfix_2026-12-14`). Copy `CONCRETE\models_data\pretrained\steel_experiment6_best.pt` (same SHA) = start of concrete1 |
| **experiment7** | `2ABC0B6569B4519ECF365A8E42A3A05BAA15FE2463920796B6D4985D08C75121` | experiment6 | experiment6 data + CSB "entire images" zoomed-out pieces + Steelcrack 2×2/3×3 mosaics, 10 epochs | **STEEL APP** (conf 0.25 + quick fix: tiles for big photos, extra conf 0.4). Test IoU: Steelcrack 0.777, Zenodo 0.774, CSB tiles 0.544, CSB full photos 0.197 (with quick fix) |
| concrete1 | `D602B8B50647D38296101D1E0D199768C07156298CA3B4F84D1F9CDB9051E91B` | experiment6 copy | CrackSeg9k walls, 800 px, 40 epochs | not used |
| **concrete2** | `19F69AE84B1F6C4E87C10BDA5311D56549E950905004B30A30DDB26E677D11FF` | concrete1 | CrackSeg9k walls + Özgenel tiles, 20 epochs | concrete app until 14 Dec 2026; now the fall-back (`CONCRETE\app\config.json.before_concrete4_2026-12-14`). Test IoU (quick fix on): CrackSeg9k 0.427, Özgenel tiles 0.756, Özgenel full 0.679, DeepCrack 0.474, SUT 0.486, DamSegment 0.155, MDMCS 0.679, RC1841 0.115 |
| concrete3 | `24F9AEF4CF17BD8A44D93104C71319C61CDC62BCCB4F996FAE8B5B9913A1AB69` | concrete2 | concrete2 data + DeepCrack + SUT-Crack zoom pieces + mosaics, 15 epochs (14 Dec 08:09–11:05) | not used (replaced by concrete4). Test IoU with quick fix: CrackSeg9k 0.404 (concrete2 0.427, worse), Özgenel tiles 0.767, Özgenel full 0.683, DeepCrack 0.670, SUT 0.547. Fails "no old test set worse" (CrackSeg9k). Results: `CONCRETE\results\compare_concrete3\` |
| **concrete4** | `6C52B938CF69DC2B704249F9F4F1C294B6AD98D0560FF48445B175CE93E0FCA5` | concrete3 | concrete3 data + CrackSeg9k train listed twice + DamSegment/MDMCS/RC1841 crack pictures (`pipeline\make_mendeley_concrete.py`, `models_data\yolo_concrete4.yaml`), 800 px, batch 6, lr0 0.0002, 12 epochs | **CONCRETE APP** since 14 Dec 2026 (user OK; conf 0.05, quick fix OFF because Validation chose "whole photo only" for this model). Trained 14 Dec 13:04–16:34. Better than concrete2 everywhere except CrackSeg9k (−0.007 IoU), accepted by the user. Severity rules unchanged (re-check concrete2 → concrete4: largest Validation share change 0.4 points, `CONCRETE\results\app\severity_recheck.md`). Test IoU: CrackSeg9k 0.420 (concrete2 0.427, slightly worse), Özgenel tiles 0.760, Özgenel full 0.687, DeepCrack 0.680, SUT 0.525, DamSegment 0.493, MDMCS 0.802 (12 pictures), RC1841 0.603. Results: `CONCRETE\results\compare_concrete4\` |

| **solar1** `SOLAR\PROJECT\SOLAR_CRACK_AI\checkpoints\solar1\solar1_best.pt` (YOLO11s **detection**, 6 classes) | `FDE59D7593467DE30985BB1B46320BBD142F42E730804814A8797D699ABA6F8E` | yolo11s.pt (COCO) | user's solar dataset (re-split), 640 px, batch 8, AdamW lr0 0.001, 80 epochs (14 Dec 18:00–18:58) | SOLAR app until 14 Dec 2026; now a fall-back (`SOLAR\app\config.before_solar2_2026-12-14.json`, conf 0.15). Test (328 pictures): mAP50 0.497, mAP50-95 0.301; per class mAP50 Physical Damage 0.658, Defective 0.629, Non Defective 0.476, Dusty 0.467, Snow 0.418, Bird Drop 0.332. Results `SOLAR\results\solar1_eval\` **Note (found 14 Dec 2026):** solar1's training data contained flipped / rotated copies of 99 of the 328 test pictures (the solar1 split only checked unflipped pictures), so its full-328 test score is TOO HIGH. The fair test is the CLEAN part: 229 test pictures without such a copy (`SOLAR\models_data\yolo_solar2_clean\test_old_clean.txt`); there solar1 has mAP50 0.497 with our own scoring code (`SOLAR\results\solar2_compare\`). |
| **solar2** `SOLAR\PROJECT\SOLAR_CRACK_AI\checkpoints\solar2\solar2_best.pt` (YOLO11s detection, 6 classes) | `B471A4DD9BDCC67194AEA9ED89B95922F4AC7D6E99FF3FC3030524DAEF1E9C64` | solar1 (copy) | solar1 train (without the 254 flipped copies) + 5 new Roboflow sets (`yolo_solar2_clean`), Bird Drop/Snow listed twice, 640 px, batch 8, lr0 0.0005, 40 epochs (14 Dec 20:23–22:00) | **SOLAR APP** since 14 Dec 2026 (user OK; conf 0.20 chosen on Validation). mAP50 (own code, IoU 0.5): **decision set (clean old 229 + all new 324) 0.528** (solar1 0.313, solar3 0.512), clean old test 0.512 (solar1 0.497), all new test sets 0.547 (solar1 0.207), full old 328 0.481 (solar1 0.520 — unfair, see note). New sets: defects 0.634, fault 0.469, cracks 0.712, bird drop 0.567. Severity rules unchanged (re-check `SOLAR\results\compare_solar3\severity_recheck_solar2.md`). Results `SOLAR\results\compare_solar3\` |
| solar3 `…\checkpoints\solar3\solar3_best.pt` | `D13AEE5F0837E92B586098DAE4872F6CB4407286735A7EEB88AF931E35CD3FC5` | solar2 (copy) | solar2 data + solar1 train pictures listed once more, lr0 0.0002, 15 epochs (14 Dec 22:02–22:48) | not used (fall-back). Decision set 0.512, clean old 0.491, all new 0.537 — slightly worse than solar2 |

## 5. Software and libraries

All three projects have their own `.venv` with the **same versions** (SOLAR\.venv = copy of CONCRETE\.venv, 14 Dec 2026) (checked 14 Dec 2026 with `pip list`).

| Software | Version | Licence | Used for |
|---|---|---|---|
| Windows 11 Home | 10.0.26300 | Microsoft | operating system |
| NVIDIA driver / GPU | 610.62, RTX 3050 Ti Laptop 4 GB | NVIDIA | GPU |
| Python | 3.14.3 | PSF | everything |
| PyTorch / torchvision | 2.15.0+cu132 / 0.29.2+cu132 | BSD-3 | model running and training |
| Ultralytics | 8.4.233 | AGPL-3.0 | YOLO training/inference |
| OpenCV (opencv-python) | 5.1.0.95 | Apache-2.0 | image processing |
| NumPy / SciPy / pandas | 2.5.4 / 1.18.1 / 3.1.2 | BSD | numbers, tables |
| Pillow (+ pillow-heif) | 13.0.0 | MIT-CMU (HPND) | reading many image types |
| matplotlib | 3.11.2 | matplotlib (PSF-based) | cross-section graphs |
| timm | 1.0.32 | Apache-2.0 | Depth Pro backbone |
| transformers / accelerate / safetensors | 5.27.0 / 1.16.0 / 0.8.0 | Apache-2.0 | Qwen3-VL, e5 |
| bitsandbytes | 0.50.2 | MIT | 4-bit Qwen on the 4 GB GPU |
| sentence-transformers | 6.3.0 | Apache-2.0 | building the RAG index |
| faiss-cpu | 1.16.1 | MIT | RAG vector search |
| PyMuPDF / pypdf | 2.2 / 7.3.1 | AGPL-3.0 / BSD-3 | reading RAG PDFs |
| Gradio / gradio_client | 6.33.0 / 2.7.2 | Apache-2.0 | web apps |
| playwright | 1.66.0 | Apache-2.0 | screenshots only (uses installed Edge) |
| imageio-ffmpeg | 0.8.2 | BSD-2 (ffmpeg binary: LGPL/GPL) | video frames |
| psutil / requests / truststore | 7.2.2 / 2.34.2 / 0.10.5 | BSD-3 / Apache-2.0 / MIT | hardware check, link download |
| Microsoft Edge (headless) | installed | Microsoft | HTML → PDF reports |
| Windows `tar` (libarchive 3.8.9), `curl` | built-in | BSD / curl | RAR extraction, downloads |
| SQLite (Python built-in) | — | public domain | report database |

## 6. RAG documents

**STEEL** (`STEEL\rag_documents\`, 1,491 passages; details `STEEL\results\rag\sources.md`)

| Document | Source | Licence / status |
|---|---|---|
| IAEA Training Course Series 26 — Non-destructive Testing | https://www-pub.iaea.org/MTCD/Publications/PDF/TCS-26_web.pdf | free IAEA publication |
| HSE — Best Practice for the Procurement and Conduct of NDT (ndt2) | https://www.hse.gov.uk/comah/assets/docs/ndt2.pdf | free UK government publication |
| BIS — Non-Destructive Testing of Metals (brochure) | https://www.bis.gov.in/wp-content/uploads/2024/11/Brochure-Non-Destructive-Testing-of-Metals.pdf | free BIS publication |
| FHWA-IF-13-020 — Repair and Retrofit of Fatigue Cracks in Steel Bridges | https://www.fhwa.dot.gov/bridge/steel/pubs/hif13020/hif13020.pdf | US government work (public domain) |
| FHWA-NHI-16-016 — Steel Bridges for Fatigue and Fracture | https://www.fhwa.dot.gov/bridge/steel/pubs/nhi16016.pdf | US government work (public domain) |
| NBS/NIST Monograph 156 — Stress Corrosion Cracking Control Measures | https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph156.pdf | US government work (public domain) |
| NASA SP-8082 — Stress-Corrosion Cracking in Metals | https://ntrs.nasa.gov/api/citations/19720010278/downloads/19720010278.pdf | US government work (public domain) |
| Wikipedia: Welding defect, Fatigue (material), Stress corrosion cracking, Hydrogen embrittlement | en.wikipedia.org | CC BY-SA 4.0 |
| 3 **project summary notes** (ISO 17637, ASTM E709, ASTM E165) | earlier project notebook cell 79 | own notes — NOT the paid standards |

**CONCRETE** (`CONCRETE\rag_documents\`, 2,322 passages; details `CONCRETE\results\rag\sources.md`)

| Document | Source | Licence / status |
|---|---|---|
| USACE EM 1110-2-2002 — Evaluation and Repair of Concrete Structures | https://www.damtoolbox.org/images/2/24/EM_1110-2-2002.pdf | US government work (public domain) |
| USBR — Guide to Concrete Repair, 2nd ed. (2015) | https://www.damtoolbox.org/images/4/40/GuideToConcreteRepair2015_Final.pdf | US government work (public domain) |
| FEMA 306 — Evaluation of Earthquake Damaged Concrete and Masonry Wall Buildings | https://nehrpsearch.nist.gov/static/files/NIST/PB2001100763.pdf | US government publication |
| FHWA NHI 03-001 — Bridge Inspector's Reference Manual Vol. 1 (concrete pages only) | https://rosap.ntl.bts.gov/view/dot/54492/dot_54492_DS1.pdf | US government work (public domain) |
| Wikipedia: Concrete degradation, Alkali–silica reaction, Spall, Concrete cover | en.wikipedia.org (API) | CC BY-SA 4.0 |
| **Project summary notes** (12 notes from the old project's `knowledge_base.json`) | `CONCRETE\original_zip_files\` | own notes — they mention FEMA/ACI/ISO but are NOT those standards |

**SOLAR** (`SOLAR\rag_documents\`, 978 passages; index `SOLAR\results\rag\index\`)

| Document | Source | Licence / status |
|---|---|---|
| IEA-PVPS T13-01:2014 — Review of Failures of Photovoltaic Modules | https://iea-pvps.org/wp-content/uploads/2020/01/IEA-PVPS_T13-01_2014_Review_of_Failures_of_Photovoltaic_Modules_Final.pdf | free IEA PVPS publication (study use) |
| IEA-PVPS T13-10:2018 — Review on Infrared and Electroluminescence Imaging for PV Field Applications | https://iea-pvps.org/wp-content/uploads/2020/01/Review_on_IR_and_EL_Imaging_for_PV_Field_Applications_by_Task_13.pdf | free IEA PVPS publication |
| IEA-PVPS T13-21:2022 — Soiling Losses: Impact on the Performance of PV Power Plants | https://iea-pvps.org/wp-content/uploads/2023/01/IEA-PVPS-T13-21-2022-REPORT-Soiling-Losses-PV-Plants.pdf | free IEA PVPS publication |
| Wikipedia: Solar panel, Photovoltaic module, Photovoltaic system, Solar cell, Soiling (solar energy), Potential-induced degradation | en.wikipedia.org (API) | CC BY-SA 4.0 |
| NREL "Best Practices for O&M of PV and Energy Storage Systems" 3rd ed. (NREL/TP-7A40-73822) | https://www.nrel.gov/docs/fy19osti/73822.pdf | free US DOE lab report — **NOT included**: nrel.gov could not be reached from this laptop |

Not included anywhere: ISO, ASTM, ACI and IEC standards (paid).

## 7. Papers and websites used for methods or advice

| What | Source | Used for |
|---|---|---|
| Dataset papers | see "How to cite" in sections 1–2 | data understanding, citations |
| Depth Pro paper | arXiv:2410.02073 | depth stage; limitation "camera-to-surface distance, not crack depth" |
| Difference hash (dHash) | N. Krawetz, "Kind of Like That", hackerfactor.com blog (2013) | near-duplicate checks between train / val / test |
| Sliced / tiled inference idea | Akyon F.C., Altinuc S.O., Temizel A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* ICIP 2022, arXiv:2202.06934 (idea only — own code `pipeline\multiscale.py`, library not used) | the "quick fix" for big photos |
| e5 paper | arXiv:2212.03533 | "query: / passage:" prefixes for RAG |
| Ultralytics docs | https://docs.ultralytics.com | training settings, YOLO label format |
| Mendeley Data public API | https://data.mendeley.com/public-api/ | reading official file sizes / SHA-256 and licences |
| RAG documents in section 6 | — | inspection, repair and cause advice in reports |

## 8. Licence summary for this study (non-commercial research)

| Item | What the licence allows | OK for this study? | Conditions to remember |
|---|---|---|---|
| Steelcrack (Apache-2.0 repo) | use, change, share | ✅ | cite He et al. 2024; keep the licence notice if shared |
| CSB (CC BY-NC-ND 4.0) | use for non-commercial purposes; **no sharing of changed versions** | ✅ (non-commercial study) | cite; do **not** publish our converted CSB pieces; no commercial use |
| Zenodo hot cracking, Özgenel, SUT-Crack, DamSegment, RC1841, MDMCS (CC BY 4.0) | any use incl. changes | ✅ | cite each; say that we changed (tiled) the data |
| CrackSeg9k (CC0) | anything | ✅ | citation is polite, not required |
| DeepCrack (non-commercial research/education only) | research and teaching | ✅ | cite Liu et al. 2019; never commercial |
| CRACK500 bundle (no licence) | unclear | ❌ skipped | only with the user's decision |
| User's solar dataset + 5 more Roboflow solar sets (all CC BY 4.0) | any use incl. changes | ✅ (Roboflow rule: SOLAR only, CC BY 4.0 / Public Domain) | cite each Roboflow project (section 2b); we re-split, removed near-copies and turned polygons into boxes |
| IEA PVPS reports (free publications) | reading, quoting with source | ✅ | the app shows document + page for every passage |
| big_crack_examples (internet photos) | unknown | test only | never train on them, never publish them |
| YOLO11 / Ultralytics (AGPL-3.0) | free use; sharing a changed program means sharing its source | ✅ | a commercial product would need an Ultralytics licence |
| Depth Pro (Apple sample-code licence) | use, change, share with the notice | ✅ | keep Apple's notice; no Apple branding |
| Qwen3-VL-2B (Apache-2.0), e5-small-v2 (MIT), FAISS (MIT), Gradio (Apache-2.0) | broad use | ✅ | keep licence notices |
| PyMuPDF (AGPL-3.0) | free use | ✅ | same AGPL note as Ultralytics |
| RAG: US government documents (public domain), IAEA/HSE/BIS (free publications), Wikipedia (CC BY-SA 4.0) | reading, quoting with source | ✅ | the app shows the source of every quoted passage |

**Overall:** everything marked USED is allowed for this **non-commercial study**. A **commercial** version would NOT be allowed as is
(CSB and DeepCrack are non-commercial; Ultralytics and PyMuPDF are AGPL).

## 9. Known limitations

1. **Very wide gaps between slabs** (for example `big_crack_examples\concrete` photo 2, "abcd1") are not detected well:
   concrete4 marks only a small part of the gap; older models painted half the photo instead.
2. **Photos taken at an angle with grass, soil or slab edges** can give false marks (edges and plants marked as crack).
   Take photos **from straight above**, close to the crack, in good even light.
3. **Big full-size steel bridge photos are still hard**: experiment7 Test IoU on CSB full photos is about **0.2**
   (0.197 with the quick fix), against 0.54 on 512-px CSB pieces.
4. **Depth Pro gives camera-to-surface distance, NOT real crack depth.** Real crack depth needs a physical test
   (for example ultrasonic testing). The millimetre sizes in reports are rough estimates (±30 %).
5. **Study / non-commercial use only**: CSB (CC BY-NC-ND) and DeepCrack (non-commercial research/education) data;
   Ultralytics YOLO and PyMuPDF are AGPL-3.0.
6. Small test sets give only rough scores: MDMCS test 12 pictures, SUT-Crack test 20, Özgenel full photos 44.
7. **SOLAR:** boxes, not exact shapes (98 % of labels are boxes); training pictures were stretched to 640×640;
   "Defective" marks a whole panel without saying what is wrong; Bird Drop is the weakest class (Test mAP50 0.33);
   cell micro-cracks and hot spots cannot be seen on a normal photo (need EL / thermal cameras); no exact power loss
   from a photo; panel tilt from Depth Pro is rarely reliable (never on 640×640 pictures); some label noise.
   **Broken / delaminated glass is often called "Dusty"; impact holes are often called "Bird Drop"** (seen in the 6 test
   pictures with solar1, solar2 and solar3). Depth Pro = camera distance, not crack depth.
   solar1 saw flipped / rotated copies of 99 of its 328 test pictures in training -> its full-328 score is too high; the
   clean 229-picture score is the fair one.
8. The AI explanation (Qwen3-VL 2B) and the advice from documents are **screening help only** — every report must be
   checked and approved by a qualified person (status PENDING HUMAN VERIFICATION until approved).

## 10. Future work (all 3 sectors)

* **All:** more training data with **exact shapes** (masks), checked licences, duplicate checks with flips/rotations.
* **CONCRETE:** wide gaps between slabs (needs labelled photos of wide gaps).
* **STEEL:** big full-size bridge photos (CSB full photos IoU about 0.2).
* **SOLAR:** better bird-drop and broken-glass data; exact crack shapes; **EL / thermal camera support** for hidden faults
  (micro-cracks, hot spots).
