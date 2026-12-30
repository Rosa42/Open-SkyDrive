# Optional one-time setup. No downloads during extraction or scoring.
param(
    [string]$Root = $(if ($env:SONIC_PRO_LAB) { $env:SONIC_PRO_LAB } else { Join-Path $env:TEMP 'sky-sonic-pro-probe' }),
    [string]$Scratch = $(if ($env:LATENT_TMP) { $env:LATENT_TMP } else { Join-Path $PSScriptRoot '..\..\.scratch\latent-object-probe' })
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
& (Join-Path $PSScriptRoot '..\sonic_temporal\assets.ps1') -Root $Root
function Save-LatentProbeAsset([string]$Path, [string]$Remote, [string]$Expected) {
    if (-not (Test-Path -LiteralPath $Path)) {
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path)
        $part = "$Path.$([Guid]::NewGuid().ToString('N')).part"
        Invoke-WebRequest -Uri "https://huggingface.co/$Remote" -OutFile $part -TimeoutSec 300
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash -ne $Expected) { throw "Invalid SHA256 for $part" }
        Move-Item -LiteralPath $part -Destination $Path
    }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash -ne $Expected) { throw "Invalid SHA256 for $Path" }
    Write-Output $Path
}
Save-LatentProbeAsset (Join-Path $Root 'heads.safetensors') 'agentex-ai/SonicDecision-Pro/resolve/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797/heads.safetensors' 'f6e75f3dc1dd20578f85d93fdf71531235b1df73f0f1f9fd396fd84d132ebc94'
Save-LatentProbeAsset (Join-Path $Root 'WorldSeek-Embedding-Mini\lowbit.json') 'WorldSeek-AI/WorldSeek-Embedding-Mini/resolve/dea71c89f8cd0282741d2ec969cda93edcd31aa9/WorldSeek-Embedding-Mini/lowbit.json' '10c1ffcf5dc1f4fafa8c9b377e725490c3569855de06d099c6157c30c91c9185'
Save-LatentProbeAsset (Join-Path $Scratch 'dinov2-int8.onnx') 'onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model_int8.onnx' 'dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc5638e0f09d61'
