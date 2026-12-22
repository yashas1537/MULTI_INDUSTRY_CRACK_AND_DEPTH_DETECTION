# Multi-Industry Crack and Defect Detection — Project Summary

**Date:** 14 December 2026 · **Use:** study / research only (non-commercial) · **Runs on:** one Windows laptop
(NVIDIA RTX 3050 Ti, 4 GB graphics memory) with free, local tools only.

## 1. Aim

The aim of this project is a helper for visual inspection. A person takes a photo (or a short video) of a steel
structure, a concrete surface or a solar panel. The app then:

* finds and marks the cracks or defects,
* gives a rough size and a rule-based severity (Low / Medium / High / Critical),
* writes a short explanation with possible causes and inspection / repair advice taken from free technical documents
  (with the source of every piece of advice), and
* makes a PDF report that a **qualified person must check and approve**.

The app is a **screening aid**. It does not replace an engineer and never says "safe" or "not safe".

## 2. How a photo is processed (the flow)

```
Upload photo / video
  -> YOLO detection (steel, concrete: crack masks; solar: boxes with 6 defect types)
  -> Depth Pro (distance from the camera to the surface -> rough mm sizes; NOT crack depth)
  -> Qwen3-VL-2B AI explanation (what the picture shows)
  -> RAG: search in free technical documents -> likely causes, inspection and repair steps, each with its source
  -> fact-check of the AI text (rules remove unsafe or made-up claims)
  -> rule-based severity from the measurements
  -> human verification: APPROVE (VERIFIED) / REJECT / NEEDS RE-INSPECTION
  -> HTML + PDF report, history and dashboard
```

All models run on the laptop, one after the other, so that they fit in 4 GB of graphics memory. On a laptop without a
suitable graphics card the app runs in a "Quick" mode (detection, severity, document search and report only).

## 3. The three sectors (three separate apps)

| Sector | What it checks | Final model | Settings | Main result |
|---|---|---|---|---|
| **STEEL** | steel structures, bridges, welds, weld micro-sections | **experiment7** (YOLO11s segmentation, crack masks) | confidence 0.25; "quick fix" ON (big photos also checked in overlapping tiles) | pixel IoU 0.777 on 530 steel close-ups |
| **CONCRETE** | concrete walls, slabs, dams, pavements, reinforced concrete | **concrete4** (YOLO11s segmentation, crack masks) | confidence 0.05; quick fix OFF | pixel IoU 0.42–0.80 on 8 test sets |
| **SOLAR** | solar panels: broken glass, defective panel, dust, bird droppings, snow, healthy | **solar2** (YOLO11s detection, boxes, 6 classes) | confidence 0.20 | mAP50 0.528 on the decision set |

The apps are started from one start page (`start_app.bat`). Only one app runs at a time because they share the
graphics card.

## 4. Datasets (short)

| Sector | Datasets (licence) |
|---|---|
| Steel | Steelcrack (He et al. 2024; 4,355 painted-steel close-ups, the original data), CSB Cracks in Steel Bridges (CC BY-NC-ND 4.0), BAM hot-cracking weld microscope images (CC BY 4.0) |
| Concrete | CrackSeg9k concrete-wall parts (CC0), Özgenel (CC BY 4.0), DeepCrack (non-commercial research), SUT-Crack (CC BY 4.0), DamSegment (CC BY 4.0), RC1841 (CC BY 4.0), MDMCS (CC BY 4.0) |
| Solar | The user's own Roboflow set "6rainstorm" plus 5 more Roboflow Universe sets, all CC BY 4.0 (Roboflow data used for SOLAR only) |

Datasets with an unclear licence were skipped (for example CRACK500). Internet example photos (`big_crack_examples`)
were used for testing only. Full details, checksums and citations: `RESOURCES.md`.

## 5. All models tried, with scores, and why the final one was chosen

Rule used every time: **settings are chosen on Validation pictures; scores are measured on Test pictures that were
never used for training or choosing.**

### 5.1 STEEL (pixel IoU on Test, confidence 0.25; 1.0 = perfect)

| Model | What changed | Steelcrack (530) | Weld microscope | Bridge pieces (CSB) |
|---|---|---|---|---|
| experiment1 (protected) | YOLO11n-seg, original Colab model | 0.765 | 0.111 | 0.362 |
| experiment2 | fine-tune, 20 epochs | 0.769 | – | – |
| experiment3 | bigger model YOLO11s-seg | 0.774 | – | – |
| experiment4 | larger pictures (800 px) | 0.776 | 0.186 | 0.364 |
| experiment5 | + weld and bridge data | 0.758 | 0.779 | 0.501 |
| experiment6 | re-tune, own data weighted twice | 0.779 | 0.776 | 0.516 |
| **experiment7 (final)** | + zoomed-out bridge photos and mosaics | **0.777** | **0.774** | **0.544** |

**Why experiment7:** almost the same as experiment6 on steel close-ups and welds (−0.002), clearly better on bridge
pieces, and with the "quick fix" it handles big full-size bridge photos better (IoU 0.197 instead of 0.128).

### 5.2 CONCRETE (pixel IoU on Test)

| Model | CrackSeg9k walls | Özgenel pieces | DeepCrack | SUT-Crack | DamSegment | MDMCS | RC1841 |
|---|---|---|---|---|---|---|---|
| concrete1 (from steel experiment6) | 0.455 | 0.470 | – | – | – | – | – |
| concrete2 (+ Özgenel) | 0.427 | 0.756 | 0.474 | 0.486 | 0.155 | 0.679 | 0.115 |
| concrete3 (+ DeepCrack, SUT-Crack) | 0.404 | 0.767 | 0.670 | 0.547 | – | – | – |
| **concrete4 (final)** (+ DamSegment, MDMCS, RC1841) | **0.420** | **0.760** | **0.680** | **0.525** | **0.493** | **0.802** | **0.603** |

**Why concrete4:** best or near-best on every test set, and a big gain on dams and reinforced concrete
(0.155 → 0.493, 0.115 → 0.603). Only on CrackSeg9k is it slightly lower than concrete2 (−0.007); the user accepted this.

### 5.3 SOLAR (box mAP50 at IoU 0.5, own scoring code; higher is better)

| Model | What changed | Decision set (553) | Clean old test (229) | New test sets (324) | Full old test (328)* |
|---|---|---|---|---|---|
| solar1 | YOLO11s detection, user's dataset only | 0.313 | 0.497 | 0.207 | 0.520* |
| **solar2 (final)** | + 5 new Roboflow sets, duplicates removed, Bird Drop / Snow weighted | **0.528** | **0.512** | **0.547** | 0.481 |
| solar3 | solar2 re-tuned with the user's pictures weighted twice | 0.512 | 0.491 | 0.537 | 0.465 |

Note (*): not a fair comparison — solar1 saw flipped copies of 99 of these 328 test pictures during training.

**Why solar2:** best on the decision set (clean old test + all new test sets), better than solar1 on the fair old
test, and 2–3 times better on new kinds of solar photos. solar3 did not improve on solar2.

## 6. Example results (before / after)

**STEEL — painted-steel close-up (photo | ground truth | before | after):**

![Steel close-up](summary_images/steel_1_steelcrack_000440.jpg)

**STEEL — weld micro-section (microscope):**

![Weld microscope](summary_images/steel_2_weld_microscope.jpg)

*Steel-bridge (CSB) and internet concrete example pictures are not shown in this public copy, because their
licences do not allow sharing them. The scores for those test sets are in section 5 and in the `results` folders.*

**SOLAR — 6 app test pictures, before | solar1 | solar2 | solar3:**

![Solar six photos](summary_images/solar_six_photos_s1_s2_s3.jpg)

## 7. Important findings

1. **Duplicate checks are essential.** Many public datasets contain near-copies of the same picture. If a copy is in the
   training set and another in the test set, the test score looks better than it really is. We compared every picture
   with a "difference hash" (dHash) and kept near-copies together in one split.
2. **Flipped and rotated copies count too.** The first solar split checked only unflipped pictures. Later we found that
   solar1 had seen flipped or rotated copies of **99 of its 328 test pictures**, so its full test score was too high.
   The fair comparison uses the **229 "clean" test pictures**. From then on, every check also compared flipped and
   rotated versions.
3. **Some public datasets are not what they look like.** One solar dataset's training pictures were mosaics of four
   tiny, zoomed-in pieces; they were not used.
4. **Depth Pro measures the distance from the camera to the surface, not the depth of a crack.** Real crack depth needs a
   physical test (for example ultrasonic testing). The millimetre sizes in the reports are rough estimates (±30 %).
5. **More varied data helped more than a bigger model.** A larger YOLO model (YOLO11m) did not fit the 4 GB graphics card;
   adding new kinds of data (welds, bridges, dams, new solar sets) gave the biggest gains.

## 8. Limitations

* Very wide gaps between concrete slabs are not detected well.
* Photos taken at an angle with grass, soil or edges can give false marks.
* Big full-size steel bridge photos are still hard (IoU about 0.2).
* SOLAR: boxes, not exact shapes; broken or delaminated glass is often called "Dusty"; impact holes are often called
  "Bird Drop"; hidden faults (cell micro-cracks, hot spots) need EL or thermal cameras.
* Depth Pro gives camera distance, not crack depth.
* The AI texts are screening help only; every report must be approved by a qualified person.
* Study / non-commercial use only (some data and software allow only non-commercial use).

## 9. Future work

* More training data with **exact shapes** (masks) for all three sectors.
* Concrete: wide gaps between slabs. Steel: big full-size bridge photos.
* Solar: better bird-drop and broken-glass data; support for **EL and thermal cameras**.

## 10. How to run the app

1. Double-click `start_app.bat` in `D:\MULTI_INDUSTRY_CRACK_DETECTION`.
2. The start page opens in the browser. Click **STEEL**, **CONCRETE** or **SOLAR**.
3. Upload a photo or video, press **Analyse**, and read the result.
4. In **Review & Verify**, a qualified person approves, rejects or asks for re-inspection.
5. Download the PDF report (History → Open).

More: `README.md` (overview), `USER_GUIDE.md` (step-by-step guide), `RESOURCES.md` (all data, models and licences).
