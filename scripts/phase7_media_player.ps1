param([Parameter(Mandatory=$true)][string]$Video, [string]$Receipt, [switch]$WpfOnly)
$ErrorActionPreference = 'Stop'
$player = $null
$legacy = $null
$stage = 'activation'

function Write-MediaResult($Result) {
    if ($Receipt) {
        $sha = (Get-FileHash -LiteralPath $Video -Algorithm SHA256).Hash.ToLowerInvariant()
        @{sha256 = $sha; windows_standard = $Result} | ConvertTo-Json -Depth 7 |
            Set-Content -LiteralPath $Receipt -Encoding UTF8
    }
    $Result | ConvertTo-Json -Compress -Depth 5
}

if (-not $WpfOnly) {
    try {
        $player = New-Object -ComObject WMPlayer.OCX
        $player.settings.autoStart = $false
        $player.settings.volume = 0
        $player.URL = (Resolve-Path -LiteralPath $Video).Path
        $stage = 'playback'
        $player.controls.play()
        $deadline = [DateTime]::UtcNow.AddSeconds(8)
        while ($player.controls.currentPosition -lt 0.2 -and [DateTime]::UtcNow -lt $deadline) {
            Start-Sleep -Milliseconds 45
        }
        $duration = $player.currentMedia.duration
        if ($duration -le 0 -or $player.controls.currentPosition -lt 0.2) { throw 'Media engine did not advance' }
        $positions = @()
        $stage = 'seek'
        foreach ($fraction in @(0.2, 0.5, 0.8)) {
            $target = $duration * $fraction
            $player.controls.currentPosition = $target
            Start-Sleep -Milliseconds 350
            $actual = $player.controls.currentPosition
            if ([Math]::Abs($actual - $target) -gt 1.25) { throw 'Media engine seek did not land near target' }
            $positions += @{target = $target; played = $actual}
        }
        $legacy = @{available = $true; validated = $true; duration = $duration; seeks = $positions; engine = 'Windows Media Player ActiveX'}
    } catch {
        $legacy = @{available = ($null -ne $player); validated = $false; reason = $_.Exception.GetType().Name; stage = $stage; engine = 'Windows Media Player ActiveX'}
    } finally {
        if ($null -ne $player) {
            $player.controls.stop()
            $player.close()
            [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($player)
        }
    }
}
if ($legacy.validated) {
    Write-MediaResult $legacy
    return
}

$windowsMedia = $null
try {
    Add-Type -AssemblyName PresentationCore
    $windowsMedia = [System.Windows.Media.MediaPlayer]::new()
    $windowsMedia.Volume = 0
    $windowsMedia.Open([Uri]::new((Resolve-Path -LiteralPath $Video).Path))
    $windowsMedia.Play()
    function Pump-Media([int]$Milliseconds) {
        $until = [DateTime]::UtcNow.AddMilliseconds($Milliseconds)
        do {
            [System.Windows.Threading.Dispatcher]::CurrentDispatcher.Invoke(
                [Action]{}, [System.Windows.Threading.DispatcherPriority]::Background
            )
            Start-Sleep -Milliseconds 35
        } while ([DateTime]::UtcNow -lt $until)
    }
    $until = [DateTime]::UtcNow.AddSeconds(5)
    while ((-not $windowsMedia.NaturalDuration.HasTimeSpan -or $windowsMedia.Position.TotalSeconds -lt 0.2) -and [DateTime]::UtcNow -lt $until) {
        Pump-Media 65
    }
    if (-not $windowsMedia.NaturalDuration.HasTimeSpan -or $windowsMedia.Position.TotalSeconds -lt 0.2) {
        throw 'Windows media subsystem did not advance'
    }
    $duration = $windowsMedia.NaturalDuration.TimeSpan.TotalSeconds
    $positions = @()
    foreach ($fraction in @(0.2, 0.5, 0.8)) {
        $target = $duration * $fraction
        $windowsMedia.Position = [TimeSpan]::FromSeconds($target)
        Pump-Media 350
        $actual = $windowsMedia.Position.TotalSeconds
        if ([Math]::Abs($actual - $target) -gt 1.25) { throw 'Windows media subsystem seek did not land near target' }
        $positions += @{target = $target; played = $actual}
    }
    Write-MediaResult @{available = $true; validated = $true; duration = $duration; seeks = $positions; engine = 'Windows WPF MediaPlayer'; legacy = $legacy}
} catch {
    Write-MediaResult @{available = ($null -ne $windowsMedia); validated = $false; reason = $_.Exception.GetType().Name; engine = 'Windows WPF MediaPlayer'; legacy = $legacy}
} finally {
    if ($null -ne $windowsMedia) { $windowsMedia.Close() }
}
