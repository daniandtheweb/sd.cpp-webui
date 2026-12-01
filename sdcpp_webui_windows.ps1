# --- Help Function ---
function Show-Help {
    param([int]$ExitCode = 0)
    Write-Host @"

Usage: .\sdcpp_webui_windows.ps1 [options]

Options:
    -h, --help                                   Show this help message
    -Server, --server                            Enable stable-diffusion.cpp's server mode
    -Listen, --listen                            Share sd.cpp-webui on your local network
    -Share, --share                              Share sd.cpp-webui online with a link
    -Autostart, --autostart                      Open the UI automatically
    -Credentials, --credentials                  Enable password protection using credentials.json.
                                                 Expected format: {"username1": "password1", "username2": "password2"}
    -Allow-Insecure-Dir, --allow-insecure-dir    Allows the usage of external or linked directories based on config.json
    -Extensions, --extensions                    Enable extensions (asks before installing their requirements)

"@
    exit $ExitCode
}

$parsedArgs = @{
    Help = $false
    Server = $false
    Listen = $false
    Share = $false
    Autostart = $false
    Credentials = $false
    AllowInsecureDir = $false
    Extensions = $false
}

foreach ($arg in $args) {
    switch -Regex ($arg) {
        '^(--help|-h)$'         { $parsedArgs.Help = $true }
        '^--server$'            { $parsedArgs.Server = $true}
        '^-Server$'             { $parsedArgs.Server = $true}
        '^--listen$'            { $parsedArgs.Listen = $true }
        '^-Listen$'             { $parsedArgs.Listen = $true }
        '^--share$'             { $parsedArgs.Share = $true }
        '^-Share$'              { $parsedArgs.Share = $true }
        '^--autostart$'         { $parsedArgs.Autostart = $true }
        '^-Autostart$'          { $parsedArgs.Autostart = $true }
        '^--credentials$'       { $parsedArgs.Credentials = $true }
        '^-Credentials$'        { $parsedArgs.Credentials = $true }
        '^--allow-insecure-dir$'{ $parsedArgs.AllowInsecureDir = $true }
        '^-Allow-Insecure-Dir$' { $parsedArgs.AllowInsecureDir = $true }
        '^--extensions$'        { $parsedArgs.Extensions = $true }
        '^-Extensions$'         { $parsedArgs.Extensions = $true }
        default {
            Write-Host "Error: Unknown command parameter: $arg" -ForegroundColor Red
            Show-Help 1
        }
    }
}

# --- Assign variables for convenience ---
$Help = $parsedArgs.Help
$Server = $parsedArgs.Server
$Listen = $parsedArgs.Listen
$Share = $parsedArgs.Share
$Autostart = $parsedArgs.Autostart
$Credentials = $parsedArgs.Credentials
$AllowInsecureDir = $parsedArgs.AllowInsecureDir
$Extensions = $parsedArgs.Extensions

$ErrorActionPreference = 'Stop'

# --- Script Directory ---
$ScriptDir = $PSScriptRoot
Set-Location $ScriptDir

if ($Help) {
    Show-Help
}

# --- sd-server.exe Check ---
if ($Server) {
    if (-not (Test-Path -Path ".\sd-server.exe") -and -not (Get-Command sd-server -ErrorAction SilentlyContinue)) {
        Write-Host "Error: '--server' flag was used, but the 'sd-server.exe' executable was not found." -ForegroundColor Red
        Write-Host "Please place the 'sd-server.exe' executable in this folder." -ForegroundColor Red
        exit 1
    }
}

# --- sd.exe Check ---
if (-not $Server) {
    if (-not (Test-Path -Path ".\sd-cli.exe") -and -not (Get-Command sd-cli -ErrorAction SilentlyContinue) -and `
        -not (Test-Path -Path ".\sd.exe") -and -not (Get-Command sd -ErrorAction SilentlyContinue)) {
        Write-Host "Error: Neither 'sd-cli.exe' nor 'sd.exe' executables were found." -ForegroundColor Red
        Write-Host "Please place the 'sd-cli.exe' or 'sd.exe' executables in this folder." -ForegroundColor Red
        exit 1
    }
}

# --- uv Setup ---
# One-time migration of the legacy environment name
if ((Test-Path -Path ".\venv") -and (-not (Test-Path -Path ".\.venv"))) {
    Move-Item -Path ".\venv" -Destination ".\.venv"
}

# Prefer a system uv; otherwise install uv into the project's .venv
if (Get-Command uv -ErrorAction SilentlyContinue) {
    $UV = "uv"
}
elseif (Test-Path -Path ".\.venv\Scripts\uv.exe") {
    $UV = ".\.venv\Scripts\uv.exe"
}
else {
    Write-Host "uv was not found: creating .venv and installing uv in it..."
    python -m venv .\.venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: failed to create the virtual environment." -ForegroundColor Red
        exit 1
    }
    & ".\.venv\Scripts\python.exe" -m pip install --disable-pip-version-check "uv==0.13.10"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: failed to install uv." -ForegroundColor Red
        exit 1
    }
    $UV = ".\.venv\Scripts\uv.exe"
}

# Sync the dependencies from uv.lock; a no-op when they are already
# installed. --inexact keeps extension-installed packages, --no-dev
# skips the dev group, --locked refuses to rewrite the lockfile.
Write-Host "Syncing dependencies..."
& $UV sync --inexact --no-dev --locked
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: failed to sync the dependencies." -ForegroundColor Red
    exit 1
}

# --- Build Python Argument List ---
$pythonArgs = @()
if ($Server) { $pythonArgs += "--server" }
if ($Listen) { $pythonArgs += "--listen" }
if ($Share) { $pythonArgs += "--share" }
if ($Autostart) { $pythonArgs += "--autostart" }
if ($Credentials) { $pythonArgs += "--credentials" }
if ($AllowInsecureDir) { $pythonArgs += "--allow-insecure-dir" }
if ($Extensions) { $pythonArgs += "--extensions" }

if ($pythonArgs.Count -eq 0) {
    Write-Host "Starting the WebUI...`n"
}
else {
    Write-Host "Starting the WebUI with arguments: $($pythonArgs -join ' ')`n"
}
& ".\.venv\Scripts\python.exe" .\main.py $pythonArgs
