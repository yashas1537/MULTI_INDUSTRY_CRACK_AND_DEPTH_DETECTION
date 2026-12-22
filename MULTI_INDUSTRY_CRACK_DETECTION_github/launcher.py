r"""MULTI-INDUSTRY CRACK DETECTION - start page (Python standard library only).

Opens http://127.0.0.1:7850 with three big buttons: STEEL, CONCRETE and SOLAR.
Only ONE app runs at a time (they share the 4 GB GPU): starting one stops the others first.
Each app uses its OWN folder and its OWN .venv:
    STEEL\.venv\Scripts\python.exe STEEL\app\app.py        -> http://127.0.0.1:7860
    CONCRETE\.venv\Scripts\python.exe CONCRETE\app\app.py  -> http://127.0.0.1:7870
    SOLAR\.venv\Scripts\python.exe SOLAR\app\app.py        -> http://127.0.0.1:7880
If one folder is missing, its button is greyed out and the others still work.
Start: double-click start_app.bat (next to this file).
"""
import html
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 7850
APPS = {
    "steel": {"name": "STEEL", "folder": HERE / "STEEL", "port": 7860, "colour": "#3b5b92",
              "text": "Steel structures, welds, forgings, bridges and microscope images of steel"},
    "concrete": {"name": "CONCRETE", "folder": HERE / "CONCRETE", "port": 7870, "colour": "#8a6a3b",
                 "text": "Concrete walls, slabs, beams and other concrete surfaces"},
    "solar": {"name": "SOLAR", "folder": HERE / "SOLAR", "port": 7880, "colour": "#b0700f",
              "text": "Solar panels: broken glass, defective panels, dust, bird droppings and snow"},
}
PROCS = {}            # key -> subprocess.Popen started by THIS launcher
LOCK = threading.Lock()
LAST_MSG = {"text": ""}


def python_of(key):
    return APPS[key]["folder"] / ".venv/Scripts/python.exe"


def available(key):
    a = APPS[key]
    return (a["folder"] / "app/app.py").exists() and python_of(key).exists()


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def app_ready(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def stop(key):
    """Stop an app that THIS launcher started (whole process tree: app + its analysis worker)."""
    p = PROCS.pop(key, None)
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        for _ in range(40):
            if not port_busy(APPS[key]["port"]):
                break
            time.sleep(0.25)


def start(key):
    """Start one app; stop the other one first. Returns a message (empty = OK)."""
    with LOCK:
        if not available(key):
            return f"The {APPS[key]['name']} folder or its .venv is missing - this app cannot start."
        for other in APPS:                      # stop every other app first (one GPU)
            if other == key:
                continue
            stop(other)
            if port_busy(APPS[other]["port"]):
                return (f"The {APPS[other]['name']} app is still running in another window (not started by this page). "
                        f"Please close that window first - only one app can use the GPU at a time.")
        a = APPS[key]
        if key in PROCS and PROCS[key].poll() is None:
            return ""
        if port_busy(a["port"]):
            return ""          # already running (started by hand) -> just open it
        env = dict(os.environ, CRACK_AI_NO_BROWSER="1", STEEL_CRACK_NO_BROWSER="1", PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        PROCS[key] = subprocess.Popen([str(python_of(key)), str(a["folder"] / "app/app.py")], cwd=str(a["folder"]),
                                      env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return ""


def status():
    out = {}
    for k, a in APPS.items():
        mine = k in PROCS and PROCS[k].poll() is None
        out[k] = {"available": available(k), "started_here": mine, "ready": app_ready(a["port"]),
                  "port": a["port"], "exited": (k in PROCS and PROCS[k].poll() is not None)}
    return out


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Multi-Industry Crack Detection</title>
<style>
body{font-family:'Segoe UI',Arial,sans-serif;margin:0;background:#f3f5f8;color:#1d2433}
header{background:linear-gradient(120deg,#1f3b63,#3b5b92);color:#fff;padding:28px 40px}
header h1{margin:0;font-size:30px} header p{margin:6px 0 0;opacity:.9}
.wrap{max-width:1180px;margin:30px auto;padding:0 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:24px}
.card{background:#fff;border-radius:16px;box-shadow:0 2px 10px rgba(0,0,0,.08);padding:26px;text-align:center}
.card h2{margin:0 0 6px;font-size:26px} .card p{min-height:44px;color:#4a5263}
button{font-size:22px;font-weight:600;color:#fff;border:0;border-radius:12px;padding:18px 10px;width:100%;cursor:pointer}
button:disabled{background:#b9bec7 !important;cursor:not-allowed}
.stop{background:#fff;color:#a33;border:2px solid #d99;font-size:15px;padding:8px;margin-top:10px}
.st{margin-top:12px;font-size:14px;color:#4a5263;min-height:20px}
.msg{margin:22px 0;padding:14px 18px;border-radius:10px;background:#fff6e0;border:1px solid #f0c36d;display:none}
.note{font-size:14px;color:#5a6273;line-height:1.5}
</style></head><body>
<header><h1>Multi-Industry Crack Detection</h1>
<p>Choose the sector. Only one app runs at a time (they share the graphics card).</p></header>
<div class="wrap">
<div id="msg" class="msg"></div>
<div class="grid">__CARDS__</div>
<p class="note" style="margin-top:28px">All apps work the same way: upload a photo or video &rarr; detection (YOLO; SOLAR finds 6 panel defect types)
&rarr; distance map (Depth Pro) &rarr; description (Qwen3-VL) &rarr; possible causes and repair guidance from that
material's own documents (RAG) &rarr; a person reviews and verifies the report.<br>
Each app keeps its own reports and history. AI results are screening only and must be checked by a qualified person.</p>
</div>
<script>
async function go(k){
  document.getElementById('st_'+k).textContent='Starting ... (this can take up to a minute)';
  const r=await fetch('/start/'+k,{method:'POST'}); const j=await r.json();
  const m=document.getElementById('msg');
  if(j.message){m.textContent=j.message;m.style.display='block';return;} m.style.display='none';
  for(let i=0;i<180;i++){ const s=await (await fetch('/status')).json();
    if(s[k].ready){ window.location.href='http://127.0.0.1:'+s[k].port+'/'; return; }
    if(s[k].exited){ document.getElementById('st_'+k).textContent='The app stopped while starting - look at its black window for the error.'; return; }
    await new Promise(r=>setTimeout(r,1000)); }
  document.getElementById('st_'+k).textContent='Still not ready - look at the app window.';
}
async function halt(k){ await fetch('/stop/'+k,{method:'POST'}); refresh(); }
async function refresh(){ const s=await (await fetch('/status')).json();
  for(const k in s){ const e=document.getElementById('st_'+k); if(!e) continue;
    e.textContent = !s[k].available ? 'Not available (folder or .venv missing)'
      : s[k].ready ? 'Running - click the button to open it' : ''; } }
refresh(); setInterval(refresh,5000);
</script></body></html>"""


def page():
    cards = ""
    for k, a in APPS.items():
        dis = "" if available(k) else " disabled"
        cards += (f'<div class="card"><h2>{a["name"]}</h2><p>{html.escape(a["text"])}</p>'
                  f'<button style="background:{a["colour"]}" onclick="go(\'{k}\')"{dis}>Open {a["name"].title()} app</button>'
                  f'<button class="stop" onclick="halt(\'{k}\')"{dis}>Stop this app</button>'
                  f'<div class="st" id="st_{k}"></div></div>')
    return PAGE.replace("__CARDS__", cards)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        b = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        if self.path == "/":
            self._send(200, page())
        elif self.path == "/status":
            self._send(200, json.dumps(status()), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):  # noqa: N802
        parts = self.path.strip("/").split("/")
        if len(parts) == 2 and parts[1] in APPS and parts[0] in ("start", "stop"):
            msg = start(parts[1]) if parts[0] == "start" else (stop(parts[1]) or "")
            self._send(200, json.dumps({"message": msg}), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def log_message(self, *a):   # keep the window quiet
        pass


def main():
    if port_busy(PORT):
        print(f"The start page is already running - opening http://127.0.0.1:{PORT}")
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("=" * 60)
    print(f"  Start page: http://127.0.0.1:{PORT}")
    print("  Keep THIS window open. Closing it also stops the app it started.")
    print("=" * 60)
    for k in APPS:
        print(f"  {APPS[k]['name']:9s}: {'ready' if available(k) else 'NOT available (folder or .venv missing)'}")
    if not os.environ.get("CRACK_AI_NO_BROWSER"):
        threading.Timer(0.8, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for k in list(PROCS):
            stop(k)


if __name__ == "__main__":
    sys.exit(main())
