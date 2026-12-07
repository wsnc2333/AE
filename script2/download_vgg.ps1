$ErrorActionPreference = "Stop"
$modelDir = Join-Path $PSScriptRoot "models"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
$target = Join-Path $modelDir "vgg_normalised.pth"
$partial = "$target.part"
if (Test-Path -LiteralPath $target) {
    if ((Get-Item -LiteralPath $target).Length -eq 80102481) {
        Write-Output "VGG weights already downloaded: $target"
        exit 0
    }
    throw "An unexpected file already exists at $target. Check it before downloading."
}
curl.exe -fL -C - --connect-timeout 30 "https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth" -o $partial
if ($LASTEXITCODE -ne 0) { throw "Download interrupted. Run this script again to resume." }
if ((Get-Item -LiteralPath $partial).Length -ne 80102481) { throw "Unexpected VGG file size; download not complete." }
Move-Item -LiteralPath $partial -Destination $target
Write-Output "Downloaded: $target"
