# Build check: open the installed app, run a job in its window, screenshot, close it, then uninstall.
$ErrorActionPreference = 'Stop'
$app = "$env:LOCALAPPDATA\Programs\StemLab\StemLab.exe"
New-Item -ItemType Directory -Force shots, wt, wt2 | Out-Null
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
try { Set-DisplayResolution -Width 1600 -Height 1000 -Force | Out-Null } catch { "resolution unchanged: $_" }

function Running { @(Get-Process StemLab -ErrorAction SilentlyContinue).Count }
function WaitFile($f, $seconds) { $end = (Get-Date).AddSeconds($seconds); while (!(Test-Path $f)) { if ((Get-Date) -gt $end) { throw "timed out waiting for $f" }; Start-Sleep 2 } }
function Shot($name) {
  $b = [System.Windows.Forms.SystemInformation]::VirtualScreen
  $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
  [System.Drawing.Graphics]::FromImage($bmp).CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
  $bmp.Save("$PWD\shots\$name.png")
  $w = [Math]::Min(1200, $b.Width); $small = New-Object System.Drawing.Bitmap $bmp, $w, ([int]($b.Height * $w / $b.Width))
  $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/jpeg'
  $p = New-Object System.Drawing.Imaging.EncoderParameters 1
  $p.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality), 45L
  $small.Save("$PWD\shots\$name.jpg", $codec, $p)
  $s = [Convert]::ToBase64String([IO.File]::ReadAllBytes("$PWD\shots\$name.jpg"))
  "-----BEGIN SCREENSHOT $name-----"
  for ($i = 0; $i -lt $s.Length; $i += 200) { $s.Substring($i, [Math]::Min(200, $s.Length - $i)) }
  "-----END SCREENSHOT-----"
}

# through the Start menu shortcut's target, as a double-click would
Start-Process $app -ArgumentList '--windowtest', "$PWD\wt"
WaitFile wt\ready.json 900
$r = Get-Content wt\ready.json -Raw; $r
Shot win-window
"processes with the window open: $(Running)"
$before = Running
Start-Process $app
Start-Sleep 25
"processes after opening it again: $(Running) (before: $before)"
if ((Running) -gt $before) { throw 'a second copy kept running' }
New-Item -ItemType File wt\go | Out-Null
for ($i = 0; $i -lt 30 -and (Running) -gt 0; $i++) { Start-Sleep 2 }
"processes after closing the window: $(Running)"
if ((Running) -gt 0) { throw 'processes left after closing the window' }
if (($r | ConvertFrom-Json).ok -ne $true) { throw 'window test failed' }

Start-Process $app -ArgumentList '--windowtest', "$PWD\wt2", '--download'
WaitFile wt2\ready.json 300
Get-Content wt2\ready.json -Raw
Start-Sleep 6
Shot win-save-dialog
Stop-Process -Name StemLab -Force
Start-Sleep 3

$un = "$env:LOCALAPPDATA\Programs\StemLab\unins000.exe"
Start-Process $un -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART' -Wait
Start-Sleep 10
if (Test-Path $app) { throw 'uninstall left the program' }
if (!(Test-Path "$env:LOCALAPPDATA\StemLab\jobs")) { throw 'a silent uninstall must keep the data' }
'uninstalled; saved jobs kept'
