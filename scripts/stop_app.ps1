[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$State = Join-Path (Split-Path -Parent $PSScriptRoot) '.app-runtime/processes.json'
if (-not (Test-Path -LiteralPath $State)) {
    Write-Host 'No SpellContext processes are recorded.'
    return
}
$Records = @(Get-Content -LiteralPath $State -Raw | ConvertFrom-Json)
$SignalFiles = @()
foreach ($Record in $Records) {
    $Process = Get-Process -Id $Record.id -ErrorAction SilentlyContinue
    if ($Process -and $Process.ProcessName -eq $Record.name -and $Process.StartTime.ToUniversalTime().Ticks.ToString() -eq $Record.start) {
        if ($Record.stop -match '^stop-[a-f0-9]{32}\.signal$') {
            $Signal = Join-Path (Split-Path -Parent $State) $Record.stop
            $SignalFiles += $Signal
            New-Item -ItemType File -Path $Signal -Force | Out-Null
            if (-not $Process.WaitForExit(8000)) { Stop-Process -InputObject $Process }
        } else {
            Stop-Process -InputObject $Process
        }
        Write-Host "Stopped SpellContext $($Record.service)."
    } else {
        Write-Host "No matching SpellContext $($Record.service) process remains."
    }
}
$SignalFiles | Select-Object -Unique | ForEach-Object { Remove-Item -LiteralPath $_ -ErrorAction SilentlyContinue }
Remove-Item -LiteralPath $State
