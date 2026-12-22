# SOLAR PANEL DEFECT AI - one-time setup on a NEW laptop (any Windows 10/11 laptop, with or without NVIDIA GPU).
# Started by setup_new_laptop.bat. Needs internet (downloads about 1-4 GB). Safe to run again.
$ErrorActionPreference = 'Continue'   # pip writes warnings to stderr; success is checked with $LASTEXITCODE
Set-Location $PSScriptRoot
function Say($t, $c = 'White') { Write-Host $t -ForegroundColor $c }
function Fail($t) { Say "`nERROR: $t" Red; Say "Take a photo of this window and send it to the person who helps you."; exit 1 }

Say "=== SOLAR PANEL DEFECT AI setup ===" Cyan
Say "Project folder: $PSScriptRoot"

# ---------- 1. Python 3.14
function Find-Python {
    foreach ($c in @("$env:LOCALAPPDATA\Programs\Python\Python314\python.exe",
                     "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe",
                     "C:\Program Files\Python314\python.exe")) { if (Test-Path $c) { return $c } }
    foreach ($cmd in @('py', 'python')) {
        if (Get-Command $cmd -ErrorAction SilentlyContinue) {
            $args_ = if ($cmd -eq 'py') { @('-3.14') } else { @() }
            try { $exe = & $cmd @args_ -c "import sys; print(sys.executable if sys.version_info[:2]==(3,14) else '')" 2>$null } catch { $exe = '' }
            if ($exe) { return $exe.Trim() }
        }
    }
    return $null
}
$py = Find-Python
if (-not $py) {
    Say "Python 3.14 not found - installing it with winget ..." Yellow
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Fail "Please install Python 3.14 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this again."
    }
    winget install --id Python.Python.3.14 -e --scope user --silent --accept-package-agreements --accept-source-agreements
    $py = Find-Python
    if (-not $py) { Fail "Python was installed but not found. Close this window and run setup_new_laptop.bat again." }
}
Say "Python: $py" Green

# ---------- 2. .venv (a .venv copied from ANOTHER laptop does not work here -> renamed, never deleted)
$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path '.venv') {
    $ok = $false
    try { & $venvPy -c "print(1)" *> $null; $ok = ($LASTEXITCODE -eq 0) } catch { $ok = $false }
    if (-not $ok) {
        $old = ".venv_from_other_laptop_$(Get-Date -Format yyyyMMdd_HHmmss)"
        Say "The .venv folder was made on another laptop and cannot be used here. Renaming it to $old" Yellow
        Say "(You can delete $old later to free space.)" Yellow
        Rename-Item '.venv' $old
    }
}
if (-not (Test-Path $venvPy)) {
    Say "Creating the Python environment .venv ..." Cyan
    & $py -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "could not create .venv" }
}
& $venvPy -m pip install --upgrade pip --quiet

# ---------- 3. PyTorch: GPU version if an NVIDIA card is present, otherwise processor-only version
$nvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$hasTorch = $false
try { & $venvPy -c "import torch" *> $null; $hasTorch = ($LASTEXITCODE -eq 0) } catch {}
if ($nvidia) {
    $cudaOk = $false
    if ($hasTorch) { $cudaOk = ((& $venvPy -c "import torch; print(torch.cuda.is_available())" 2>$null) -eq 'True') }
    if (-not $cudaOk) {
        foreach ($cu in @('cu132', 'cu130', 'cu128', 'cu126')) {
            Say "NVIDIA graphics card found - installing PyTorch GPU version ($cu, about 3 GB) ..." Cyan
            & $venvPy -m pip install --upgrade --force-reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$cu"
            if ($LASTEXITCODE -eq 0 -and ((& $venvPy -c "import torch; print(torch.cuda.is_available())" 2>$null) -eq 'True')) { $cudaOk = $true; break }
            Say "  $cu did not work with this graphics driver, trying an older one ..." Yellow
        }
    }
    if (-not $cudaOk) {
        Say "The GPU could not be used (graphics driver too old?). The app will run in Quick mode on the processor." Yellow
        Say "Tip: update the NVIDIA driver (GeForce Experience / nvidia.com), then run this setup again." Yellow
        if (-not $hasTorch) { & $venvPy -m pip install torch torchvision }
    } else {
        & $venvPy -m pip install bitsandbytes==0.50.2
    }
} elseif (-not $hasTorch) {
    Say "No NVIDIA graphics card - installing PyTorch processor-only version (about 300 MB) ..." Cyan
    & $venvPy -m pip install torch torchvision
}
if ($LASTEXITCODE -ne 0) { Fail "PyTorch could not be installed (check the internet connection)" }

# ---------- 4. the other packages
Say "Installing the other packages (a few minutes) ..." Cyan
& $venvPy -m pip install -r requirements_app.txt
if ($LASTEXITCODE -ne 0) { Fail "packages could not be installed (check the internet connection)" }

# ---------- 5. check
Say "`nChecking the installation ..." Cyan
& $venvPy -c "import torch, ultralytics, gradio, cv2, transformers, faiss; print('All packages OK. PyTorch', torch.__version__, '| GPU usable:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { Fail "a package is missing" }
& $venvPy app\hardware.py
Say "`n=== SETUP FINISHED ===" Green
Say "Start the app: double-click start_app.bat"
Say "First analysis needs internet once: it downloads the small document-search model (130 MB)"
Say "and, on laptops with an NVIDIA GPU, the Qwen text model (4.3 GB) - unless you copied the models_cache folder."
