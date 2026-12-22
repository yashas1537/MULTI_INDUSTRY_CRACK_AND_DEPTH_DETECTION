# Solar web app end-to-end test

## 0. Rules (offline)
- PASS  fact-check: invented power-loss % replaced -> The exact power loss cannot be known from a photo; it needs monitoring
- PASS  fact-check: a power-loss % WITH a cited source is kept
- PASS  fact-check: crack depth from a photo replaced
- PASS  fact-check: electrical-safety note added to handling a broken module
- PASS  severity rules: small dust -> Low, physical damage -> High, only healthy panel -> None

## 1. Upload checks
- PASS  wrong file type rejected: ❌ This file ('.txt') is not a picture or video that the app can read. Drawings (SVG), PDFs and documents are n
- PASS  too-long video rejected: ❌ This video is 130 seconds long. The limit is 120 seconds (2 minutes). Please cut it shorter and try again.
- PASS  18 s video accepted: ✅ Video ready: **test_video_18s.mp4** — 18 s, 640×480. Choose how many frames pe

## 2. Analyses
- PASS  physical_damage.jpg: 93 s -> SOL-20261214-225543-27E1 | ✅ **Analysis finished.** Report **SOL-20261214-225543-27E1** is saved and waits for a person to chec
- PASS  defective.png: 84 s -> SOL-20261214-225717-8470 | ✅ **Analysis finished.** Report **SOL-20261214-225717-8470** is saved and waits for a person to chec
- PASS  dusty.png: 83 s -> SOL-20261214-225840-D331 | ✅ **Analysis finished.** Report **SOL-20261214-225840-D331** is saved and waits for a person to chec
- PASS  bird_drop.png: 80 s -> SOL-20261214-230004-7D4F | ✅ **Analysis finished.** Report **SOL-20261214-230004-7D4F** is saved and waits for a person to chec
- PASS  snow.png: 88 s -> SOL-20261214-230124-6A67 | ✅ **Analysis finished.** Report **SOL-20261214-230124-6A67** is saved and waits for a person to chec
- PASS  no_defect_panel.png: 8 s -> SOL-20261214-230252-1B91 | ℹ️ **No defect detected.** Report **SOL-20261214-230252-1B91** is saved — you can still review and v
- PASS  test_video_18s.mp4: 153 s -> SOL-20261214-230259-37DD | ✅ **Analysis finished.** Report **SOL-20261214-230259-37DD** is saved and waits for a person to chec
- PASS  healthy-panel picture -> 'no defect' report saved (severity None)
- PASS  physical damage found -> rule severity Critical ({'Physical Damage': 1})
- INFO  dusty.png: found {'Dusty': 1} -> rule severity Low, AI opinion Medium
- INFO  bird_drop.png: found {'Bird Drop': 1, 'Defective': 3, 'Dusty': 1} -> rule severity Medium, AI opinion Low
- INFO  snow.png: found {'Snow': 14} -> rule severity Medium, AI opinion Medium
- INFO  defective.png: found {'Bird Drop': 1, 'Defective': 1, 'Dusty': 1} -> rule severity High, AI opinion Low
- PASS  video: 18 frames sampled, 15 with defects, 3 top frames analysed, overlay video overlay_video.mp4
- PASS  physical_damage.jpg: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  defective.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  dusty.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  bird_drop.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  snow.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  no_defect_panel.png: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION
- PASS  test_video_18s.mp4: report.html + report.pdf exist, status PENDING HUMAN VERIFICATION

## 2b. Depth inside boxes, tilt, AI texts
- PASS  physical_damage: depth-in-boxes picture + distance for every box (#1 Physical Damage 1.82 m)
- INFO  physical_damage: tilt -> not reliable (picture is exactly 640×640 - it may be stretched (like the training pictures), so angles are distorted); raw value 18.8° - do not use
- PASS  report shows depth table + depth warning
- PASS  healthy panel: 'no defect box - depth not used'
- PASS  AI description + causes + maintenance guidance with 6 cited solar passages
- PASS  RAG used only SOLAR documents: ['IEA_PVPS_T13-01_2014_Review_of_Failures_of_PV_Modules.pdf', 'IEA_PVPS_T13-10_2018_Review_IR_EL_Imaging_PV_Field.pdf', 'IEA_PVPS_T13-21_2022_Soiling_Losses_PV_Plants.pdf', 'Wikipedia_Soiling_solar_energy.txt']

## 3. Human verification
- PASS  approve without name/role is refused
- PASS  approve with edits: ✅ Report **SOL-20261214-225543-27E1** is now **VERIFIED** by Test Reviewer. The HTML and P
- PASS  reject: ✖ Report **SOL-20261214-225840-D331** was **REJECTED**. It can be reviewed again
- PASS  rejected report re-reviewed and approved
- PASS  needs re-inspection: ↻ Report **SOL-20261214-230259-37DD** is marked **NEEDS RE-INSPECTION**. The HTM
- PASS  triage flag raises Low -> High: High
- PASS  triage flag never lowers the severity (Critical stays Critical)
- PASS  triage flags shown in the HTML report
- PASS  AI original and human-edited description are both stored
- PASS  both reviews of the re-reviewed report are kept
- PASS  PDF shows Solar report + VERIFIED + reviewer name (1469 KB)

## 4. History and dashboard
- PASS  history: 17 report(s) found.
- PASS  filter status=VERIFIED: 6 report(s) found.
- PASS  search 'bird_drop': 3 report(s) found.
- PASS  re-open a report from history (viewer + downloads)
- PASS  dashboard renders

**46 passed, 0 failed**
