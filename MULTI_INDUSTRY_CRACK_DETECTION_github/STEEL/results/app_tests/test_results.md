# Web app end-to-end test

## 1. Upload checks
- PASS  wrong file type rejected: ❌ This file ('.txt') is not a picture or video that the app can read. Drawings (SVG), PDFs and documents are n
- PASS  too-long video rejected: ❌ This video is 130 seconds long. The limit is 120 seconds (2 minutes). Please cut it shorter and try again.
- PASS  18 s video accepted: ✅ Video ready: **test_video_18s.mp4** — 18 s, 640×480. Choose how many frames pe

## 2. Analyses
- PASS  000001.png: 96 s -> SCR-20261214-230606-3695 | ✅ **Analysis finished.** Report **SCR-20261214-230606-3695** is saved and waits for a person to chec
- PASS  test_000265.jpg: 75 s -> SCR-20261214-230737-53E3 | ✅ **Analysis finished.** Report **SCR-20261214-230737-53E3** is saved and waits for a person to chec
- PASS  000397.png: 70 s -> SCR-20261214-230851-BD2C | ✅ **Analysis finished.** Report **SCR-20261214-230851-BD2C** is saved and waits for a person to chec
- PASS  no_crack_crop.png: 15 s -> SCR-20261214-231007-D7F0 | ℹ️ **No crack detected.** Report **SCR-20261214-231007-D7F0** is saved — you can still review and ve
- PASS  test_video_18s.mp4: 112 s -> SCR-20261214-231016-2467 | ✅ **Analysis finished.** Report **SCR-20261214-231016-2467** is saved and waits for a person to chec
- PASS  crack-free image -> 'no crack' report saved
- PASS  video: 18 frames sampled, 13 with cracks, 3 top frames analysed, overlay video overlay_video.mp4
- PASS  000001.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Low, AI opinion Medium
- PASS  test_000265.jpg: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Low, AI opinion Medium
- PASS  000397.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity High, AI opinion Medium
- PASS  no_crack_crop.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity None, AI opinion None
- PASS  test_video_18s.mp4: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity High, AI opinion Medium
- PASS  000001.png: crack-only depth image + cross-section graph saved (zoom runs 3, zoom panel yes)
- PASS  000001.png: camera-distance difference for every crack: #1 -1.4 (within noise); #2 -0.4 (within noise); #3 -2.5 (within noise)
- PASS  000001.png: report shows crack-only depth, per-crack table and the depth warning
- PASS  no_crack_crop.png: 'No crack - no crack depth view' picture + text in the report
- PASS  test_video_18s.mp4: crack-only depth image for each analysed frame

## 3. Human verification
- PASS  approve without name/role is refused
- PASS  approve with edits: ✅ Report **SCR-20261214-230606-3695** is now **VERIFIED** by Test Reviewer. The HTML and P
- PASS  reject: ✖ Report **SCR-20261214-230737-53E3** was **REJECTED**. It can be reviewed again
- PASS  rejected report re-reviewed and approved
- PASS  needs re-inspection: ↻ Report **SCR-20261214-231016-2467** is marked **NEEDS RE-INSPECTION**. The HTM
- PASS  AI original and human-edited description are both stored
- PASS  both reviews of the re-reviewed report are kept
- PASS  PDF shows VERIFIED + reviewer name (1862 KB)

## 4. History and dashboard
- PASS  history: 83 report(s) found.
- PASS  filter status=VERIFIED: 23 report(s) found.
- PASS  search '000397': 13 report(s) found.
- PASS  re-open a report from history (viewer + downloads)
- PASS  dashboard renders

**33 passed, 0 failed**
