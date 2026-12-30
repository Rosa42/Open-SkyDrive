# Optional co-load only. Reuse the verified tokenizer from WorldSeek.
param([string]$Target = (Join-Path $PSScriptRoot '..\..\..\.scratch\latent-object-probe\perf'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = [IO.Path]::GetFullPath($Target)
$repo = 'https://huggingface.co/agentex-ai/SonicDecision-Pro/resolve/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797'
$null = New-Item -ItemType Directory -Force -Path (Join-Path $root 'onnx')
foreach ($file in @('onnx/heads.onnx', 'onnx/backbone_wasm_q4.onnx')) {
    $path = Join-Path $root $file
    $expected = if ($file -eq 'onnx/heads.onnx') {
        '27c6fe4f0043b3b38b65f6904cbc5e31b66c82f7e52d28a97e9a5e32591c8156'
    } else {
        '90c8f58aa43e9eff3d734b6231ad1c429b860fbaecf799a19c226cc2652d9c07'
    }
    if (-not (Test-Path -LiteralPath $path)) {
        $part = "$path.$([Guid]::NewGuid().ToString('N')).part"
        Invoke-WebRequest -Uri "$repo/$file" -OutFile $part -TimeoutSec 300
        if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $expected) {throw "SHA mismatch for $file"}
        Move-Item -LiteralPath $part -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected) {throw "SHA mismatch for $file"}
    Write-Output "Verified $file"
}
