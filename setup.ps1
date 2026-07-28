<#
Setup script for the Multi-Agent Indian Stock Sentiment System (Windows/PowerShell).

Run this from inside the multi_agent_stock_ai folder:
    .\setup.ps1

If PowerShell blocks the script with an execution-policy error, run this
once first (in an elevated or normal PowerShell prompt):
    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>

$ErrorActionPreference = "Stop"

function Write-Step($msg) {
    Write-Host ""
    Write-Host "==> $msg" -ForegroundColor Cyan
}

# 1. Check Python is on PATH and is 3.11+
Write-Step "Checking Python installation"
try {
    $pyVersionRaw = (python --version) 2>&1
} catch {
    Write-Host "Python was not found on PATH. Install Python 3.11+ from https://python.org/downloads" -ForegroundColor Red
    Write-Host "During install, make sure to tick 'Add python.exe to PATH'." -ForegroundColor Red
    exit 1
}
Write-Host "Found: $pyVersionRaw"
$verMatch = [regex]::Match($pyVersionRaw, '(\d+)\.(\d+)')
$major = [int]$verMatch.Groups[1].Value
$minor = [int]$verMatch.Groups[2].Value
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 11)) {
    Write-Host "Python 3.11+ is required (found $major.$minor). Please upgrade." -ForegroundColor Red
    exit 1
}

# 2. Create virtual environment if it doesn't exist yet
Write-Step "Creating virtual environment (.\venv)"
if (-not (Test-Path ".\venv")) {
    python -m venv venv
} else {
    Write-Host "venv already exists, skipping creation."
}

# 3. Activate it for the rest of this script
Write-Step "Activating virtual environment"
. .\venv\Scripts\Activate.ps1

# 4. Upgrade pip, then install requirements
Write-Step "Upgrading pip"
python -m pip install --upgrade pip

Write-Step "Installing requirements.txt"
$installFailed = $false
try {
    pip install -r requirements.txt
} catch {
    $installFailed = $true
}

if ($installFailed) {
    Write-Host "Full install failed - retrying without chromadb/sentence-transformers" -ForegroundColor Yellow
    Write-Host "(these two are optional: only used for semantic re-ranking of companies;" -ForegroundColor Yellow
    Write-Host "the pipeline runs fine without them and just skips that one enrichment step)" -ForegroundColor Yellow
    Get-Content requirements.txt | Where-Object { $_ -notmatch "chromadb|sentence-transformers" } | Set-Content requirements-core.txt
    pip install -r requirements-core.txt
}

# 5. Set up .env from the template if it doesn't exist yet
Write-Step "Setting up .env"
if (-not (Test-Path ".\.env")) {
    Copy-Item ".env.example" ".env"
    Write-Host ".env created from .env.example - edit it now and add your API keys:" -ForegroundColor Yellow
    Write-Host "  - OPENAI_API_KEY      (required)"
    Write-Host "  - INDIAN_STOCK_API_KEY (recommended - https://indianapi.in)"
    Write-Host "  - MARKETAUX_API_KEY / NEWSAPI_KEY / GNEWS_API_KEY (at least one recommended)"
} else {
    Write-Host ".env already exists, leaving it alone."
}

# 6. Run the offline tests (no API keys/network needed) as a sanity check
Write-Step "Running offline sanity tests"
try {
    pip show pytest > $null 2>&1
    pytest tests/ -v
} catch {
    Write-Host "pytest not available or tests failed to run automatically - you can skip this." -ForegroundColor Yellow
}

Write-Step "Setup complete"
Write-Host "Next steps:"
Write-Host "  1. Open .env and fill in your API keys (see .env.example for signup links)."
Write-Host "  2. Run:  python main.py --profile sample_data\sample_investor_profile.json"
Write-Host ""
Write-Host "Remember to activate the venv in any NEW terminal window with:"
Write-Host "  .\venv\Scripts\Activate.ps1"
