# Concrete web app end-to-end test

## 1. Upload checks
- PASS  wrong file type rejected: ❌ This file ('.txt') is not a picture or video that the app can read. Drawings (SVG), PDFs and documents are n
- PASS  too-long video rejected: ❌ This video is 130 seconds long. The limit is 120 seconds (2 minutes). Please cut it shorter and try again.
- PASS  18 s video accepted: ✅ Video ready: **test_video_18s.mp4** — 18 s, 640×480. Choose how many frames pe

## 2. Analyses
- PASS  crack_rissbilder.png: 84 s -> SCR-20261214-231239-3A04 | ✅ **Analysis finished.** Report **SCR-20261214-231239-3A04** is saved and waits for a person to chec
- PASS  crack_volker.jpg: 82 s -> SCR-20261214-231358-CE0F | ✅ **Analysis finished.** Report **SCR-20261214-231358-CE0F** is saved and waits for a person to chec
- PASS  crack_rissbilder_2.png: 74 s -> SCR-20261214-231520-6C79 | ✅ **Analysis finished.** Report **SCR-20261214-231520-6C79** is saved and waits for a person to chec
- PASS  no_crack_wall.png: 9 s -> SCR-20261214-231634-0C38 | ℹ️ **No crack detected.** Report **SCR-20261214-231634-0C38** is saved — you can still review and ve
- PASS  test_video_18s.mp4: 118 s -> SCR-20261214-231643-0E01 | ✅ **Analysis finished.** Report **SCR-20261214-231643-0E01** is saved and waits for a person to chec
- PASS  crack-free image -> 'no crack' report saved
- PASS  video: 18 frames sampled, 15 with cracks, 3 top frames analysed, overlay video overlay_video.mp4
- PASS  crack_rissbilder.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Medium, AI opinion Medium
- PASS  crack_volker.jpg: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Critical, AI opinion Medium
- PASS  crack_rissbilder_2.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Low, AI opinion Medium
- PASS  no_crack_wall.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity None, AI opinion None
- PASS  test_video_18s.mp4: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION, rule severity Critical, AI opinion Medium
- PASS  crack_rissbilder.png: crack-only depth image + cross-section graph saved (zoom runs 2, zoom panel yes)
- PASS  crack_rissbilder.png: camera-distance difference for every crack: #1 -0.5 (within noise); #2 -0.2 (within noise); #3 +0.2 (within noise); #4 +0.0 (within noise); #5 -1.1 (within noise); #6 -1.1 (within noise); #7 -0.2 (within noise); #8 -0.3 (within noise); #9 -0.1 (within noise)
- PASS  crack_rissbilder.png: report shows crack-only depth, per-crack table and the depth warning
- PASS  no_crack_wall.png: 'No crack - no crack depth view' picture + text in the report
- PASS  test_video_18s.mp4: crack-only depth image for each analysed frame

## 3. Human verification
- PASS  approve without name/role is refused
- PASS  approve with edits: ✅ Report **SCR-20261214-231239-3A04** is now **VERIFIED** by Test Reviewer. The HTML and P
- PASS  reject: ✖ Report **SCR-20261214-231358-CE0F** was **REJECTED**. It can be reviewed again
- PASS  rejected report re-reviewed and approved
- PASS  needs re-inspection: ↻ Report **SCR-20261214-231643-0E01** is marked **NEEDS RE-INSPECTION**. The HTM
- PASS  triage flag raises Low -> High: High
- PASS  triage flag never lowers the severity (Critical stays Critical)
- PASS  triage flags shown in the HTML report
- PASS  crack-density heatmap saved (max 18.3 % of window)
- PASS  AI original and human-edited description are both stored
- PASS  both reviews of the re-reviewed report are kept
- PASS  PDF shows VERIFIED + reviewer name (2231 KB)

## 4. History and dashboard
- PASS  history: 46 report(s) found.
- PASS  filter status=VERIFIED: 21 report(s) found.
- PASS  search 'crack_rissbilder_2': 7 report(s) found.
- PASS  re-open a report from history (viewer + downloads)
- PASS  dashboard renders

**37 passed, 0 failed**
