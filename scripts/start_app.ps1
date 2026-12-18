[CmdletBinding()]
param(
    [ValidateRange(1,65535)][int]$BackendPort = 8765,
    [ValidateRange(1,65535)][int]$FrontendPort = 5173,
    [string]$PythonPath
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Frontend = Join-Path $Root 'app/frontend'
$Python = if ($PythonPath) { (Resolve-Path -LiteralPath $PythonPath).Path } else { Join-Path $Root '.app-venv/Scripts/python.exe' }
$Node = (Get-Command node -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$Runtime = Join-Path $Root '.app-runtime'
$State = Join-Path $Runtime 'processes.json'
if (-not (Test-Path -LiteralPath $Python) -or -not (Test-Path -LiteralPath (Join-Path $Frontend 'node_modules/vite/bin/vite.js'))) {
    throw 'Dependencies are missing. Run .\scripts\setup_app.ps1 first.'
}
if ($BackendPort -eq $FrontendPort) { throw 'Choose different backend and frontend ports.' }
if (Test-Path -LiteralPath $State) { throw 'A local process record exists. Run .\scripts\stop_app.ps1 first.' }
foreach ($Port in @($BackendPort, $FrontendPort)) {
    $Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
    try { $Listener.Start() } catch { throw "Port $Port is unavailable. Choose another port." }
    finally { $Listener.Stop() }
}
& $Python (Join-Path $PSScriptRoot 'run_app_backend.py') --verify
if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed.' }
New-Item -ItemType Directory -Path $Runtime -Force | Out-Null
$BackendUrl = "http://127.0.0.1:$BackendPort"
$FrontendUrl = "http://127.0.0.1:$FrontendPort"
$Records = @()
$OldBack = $env:SPELLCONTEXT_BACKEND_PORT
$OldFront = $env:SPELLCONTEXT_FRONTEND_PORT
$OldSignal = $env:SPELLCONTEXT_STOP_FILE
$StopName = 'stop-' + [Guid]::NewGuid().ToString('N') + '.signal'
$StopFile = Join-Path $Runtime $StopName
$env:SPELLCONTEXT_BACKEND_PORT = "$BackendPort"
$env:SPELLCONTEXT_FRONTEND_PORT = "$FrontendPort"
$env:SPELLCONTEXT_STOP_FILE = $StopFile

function Remember-Process($Process, [string]$Label) {
    $Process.Refresh()
    if ($Process.HasExited) { throw "$Label exited during launch. Read the logs in $Runtime." }
    return @{ id = $Process.Id; name = $Process.ProcessName; start = $Process.StartTime.ToUniversalTime().Ticks.ToString(); service = $Label; stop = $StopName }
}
try {
    $Back = Start-Process -FilePath $Python -ArgumentList @('scripts/run_app_backend.py', '--port', "$BackendPort") -WorkingDirectory $Root `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $Runtime 'backend.log') -RedirectStandardError (Join-Path $Runtime 'backend.err.log')
    $Records += Remember-Process $Back 'backend'
    $Front = Start-Process -FilePath $Node -ArgumentList @('local-server.mjs') -WorkingDirectory $Frontend `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $Runtime 'frontend.log') -RedirectStandardError (Join-Path $Runtime 'frontend.err.log')
    $Records += Remember-Process $Front 'frontend'
    $Records | ConvertTo-Json | Set-Content -LiteralPath $State -Encoding utf8
    $Ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($Back.HasExited -or $Front.HasExited) { break }
        try {
            $Result = Invoke-RestMethod "$BackendUrl/api/health" -TimeoutSec 1 -ErrorAction Stop
            $Page = Invoke-WebRequest $FrontendUrl -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop
            if ($Result.status -eq 'ready' -and $Page.Content -match 'SpellContext') { $Ready = $true; break }
        } catch { Start-Sleep -Milliseconds 400 }
    }
    if (-not $Ready) { throw "Startup failed. Inspect the service logs in $Runtime." }
    Write-Host "SpellContext: $FrontendUrl"
    Write-Host "API docs:     $BackendUrl/docs"
    Write-Host 'Stop with .\scripts\stop_app.ps1.'
} catch {
    New-Item -ItemType File -Path $StopFile -Force | Out-Null
    foreach ($Record in $Records) {
        $Process = Get-Process -Id $Record.id -ErrorAction SilentlyContinue
        if ($Process -and $Process.ProcessName -eq $Record.name -and $Process.StartTime.ToUniversalTime().Ticks.ToString() -eq $Record.start) {
            if (-not $Process.WaitForExit(4000)) { Stop-Process -InputObject $Process -ErrorAction SilentlyContinue }
        }
    }
    Remove-Item -LiteralPath $StopFile -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $State) { Remove-Item -LiteralPath $State }
    throw
} finally {
    $env:SPELLCONTEXT_BACKEND_PORT = $OldBack
    $env:SPELLCONTEXT_FRONTEND_PORT = $OldFront
    $env:SPELLCONTEXT_STOP_FILE = $OldSignal
}
