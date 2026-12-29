# Exercise live VRAM controls on a private engine instance. Run with PowerShell 7.
param([string]$Exe = "$PSScriptRoot\..\HyperLLM.exe")
$ErrorActionPreference = 'Stop'
$null = New-Item -ItemType Directory -Path "$PSScriptRoot\..\trace" -Force
$root = Resolve-Path "$PSScriptRoot\..\..\.."
$config = Get-Content "$root\engine\running.json" -Raw | ConvertFrom-Json
$info = [Diagnostics.ProcessStartInfo]::new((Resolve-Path $Exe).Path)
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardInput = $info.RedirectStandardOutput = $info.RedirectStandardError = $true
$info.Environment['HYPER_VERIFY'] = '1'
$info.Environment['STRATA_DMTP'] = '0'
foreach ($key in '--native','--ple-gguf','--expert-profile') {
    $index = [array]::IndexOf($config.args,$key)
    if ($index -lt 0) { throw "Missing $key" }
    $info.ArgumentList.Add($key)
    $info.ArgumentList.Add($config.args[$index+1])
}
foreach ($arg in '--mtp',$config.qwen4_mtp,'--spec','4','--spec-min-p','0.5','--max-context','262144','--vram-reserve-mib','512') {
    $info.ArgumentList.Add($arg)
}
function Set-TestReserve([int]$mib) {
    $view.Write(96,$mib)
    $view.Write(80,[uint32]($view.ReadUInt32(80)+1))
}
function Get-TestCacheMiB {
    $view.Write(16,[uint64][Environment]::TickCount64)
    $view.ReadUInt64(136) / 1MB
}
$engine = [Diagnostics.Process]::Start($info)
$errors = $engine.StandardError.ReadToEndAsync()
try {
    $ready = $engine.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(60)).GetAwaiter().GetResult()
    if ($ready -notlike 'READY *') { throw "Startup failed $ready" }
    $map = [IO.MemoryMappedFiles.MemoryMappedFile]::OpenExisting("Local\StrataLive.$($engine.Id)")
    $view = $map.CreateViewAccessor()
    if ($view.ReadUInt32(0) -ne 0x4C565453 -or $view.ReadUInt32(4) -ne 2) { throw 'Unexpected monitor ABI' }
    $null = Get-TestCacheMiB
    Start-Sleep -Milliseconds 500
    $initial = Get-TestCacheMiB
    $ids = (Get-Content "$root\native\out\testeng\tokens_8000.txt" -Raw).Trim() -replace '\s+',' '
    $engine.StandardInput.WriteLine("GEN 192 $ids")
    $tokens = @()
    do {
        $line = $engine.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(60)).GetAwaiter().GetResult()
        if (!$line -or $line.StartsWith('ERR')) { throw "Request failed $line" }
        if ($line.StartsWith('RESUME')) { Set-TestReserve 2048 }
        if ($line.StartsWith('T ')) { $tokens += [int]$line.Substring(2) }
        $null = Get-TestCacheMiB
    } until ($line.StartsWith('DONE'))
    $low = Get-TestCacheMiB
    if ($view.ReadUInt32(100) -ne $view.ReadUInt32(80) -or $low -ge $initial) { throw "No shrink from $initial to $low" }
    if ($tokens.Count -ne 192) { throw 'Incomplete decode' }
    Set-TestReserve -1
    Start-Sleep -Milliseconds 1000
    if ((Get-TestCacheMiB) -gt $low+64) { throw 'Grew during cooldown' }
    for ($i=0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 200
        $back = Get-TestCacheMiB
        if ($back -ge $initial-256) { break }
    }
    Write-Output "Expert MiB before, under pressure, after recovery = $initial, $low, $back"
    if ($back -le $low) { throw 'No cache recovery' }
    $engine.StandardInput.WriteLine('QUIT')
    if (!$engine.WaitForExit(60000)) { throw 'Verification timed out' }
    $log = $errors.GetAwaiter().GetResult()
    if ($engine.ExitCode -or $log -notmatch 'Verified 10240 experts: 0 damaged, 0 misplaced') { throw 'Expert verification failed' }
    $tokens | ConvertTo-Json -Compress | Set-Content "$PSScriptRoot\..\trace\reserve-tokens.json"
} finally {
    if ($view) { $view.Dispose() }
    if ($map) { $map.Dispose() }
    if (!$engine.HasExited) { $engine.Kill(); $engine.WaitForExit() }
    Write-Output $errors.GetAwaiter().GetResult()
    $engine.Dispose()
}
