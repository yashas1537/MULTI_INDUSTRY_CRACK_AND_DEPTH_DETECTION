# Using STEEL CRACK AI on another laptop

The app now works on **any Windows 10/11 laptop**. It checks the laptop when it starts and picks a mode:

| Laptop | Mode | What runs | Time per photo |
|---|---|---|---|
| NVIDIA GPU with 4 GB or more, 12 GB+ RAM | **Full** | crack detection, severity, Depth Pro (mm estimates), AI-written texts (Qwen), document search | about 1 minute |
| NVIDIA GPU with 2.5–4 GB, or less RAM | **Standard** | everything except Depth Pro / mm estimates | under 1 minute |
| No NVIDIA GPU (Intel / AMD graphics), any RAM (8 GB is fine) | **Quick** | crack detection, severity, crack table, document search, report (simple texts made from the measurements) | about 15 seconds |

The mode is shown at the top of the app and in every report.
You can force a mode in `app\config.json`: `"analysis_mode": "quick"` (fastest) or `"full"`.
On a laptop with 16 GB RAM but no NVIDIA GPU you may set `"depth_on_cpu": true` (Depth Pro on the processor, 1–3 min per photo).

## Steps

1. **Copy the whole folder** `MULTI_INDUSTRY_CRACK_DETECTION` (or only its `STEEL` folder) to the new laptop's
   internal disk (for example `D:\MULTI_INDUSTRY_CRACK_DETECTION`). A pendrive works but is slow.
   - You do **not** need to copy the `.venv` folder (8 GB) — it only works on the laptop where it was made.
     If you copy it anyway, the setup renames it and makes a new one.
   - Copy the `STEEL\models` folder too (Qwen, embedding model, Depth Pro) — this saves downloading about 6 GB.
2. Connect to the **internet** and double-click **`setup_new_laptop.bat`**. It installs Python 3.14 (if missing),
   the right PyTorch (GPU or processor-only) and all packages. Wait until it says **SETUP FINISHED** (5–20 min).
3. Double-click **`start_app.bat`**.

Reports and the database are kept in the `STEEL\app_data` folder inside the project, so they move with it.
(The CONCRETE app works the same way: `CONCRETE\setup_new_laptop.bat`, data in `CONCRETE\app_data`.)

## Notes
- Only **NVIDIA** graphics cards speed up the AI. Intel / AMD graphics → Quick mode.
- If the laptop has an NVIDIA card but the app says "not usable", update the NVIDIA driver and run the setup again.
