# Dot-source from the project root. This process only, no installation or downloads.
param(
  [ValidateSet("cpu","cuda","dml")] [string]$Device="cpu",
  [string]$CudaLib="E:\projects\dsh-pet\validation\models\runtime\jev011-cu128-py312\Lib\site-packages\torch\lib"
)
$py=Join-Path $PWD ".venv\Scripts\python.exe"
$d=Join-Path $PWD "benchmarks\sonic_spatial"
$env:SONIC_PRO_LAB=Join-Path $env:TEMP "sky-sonic-pro-probe"
$env:SPATIAL_CACHE=Join-Path $env:TEMP "sky-spatial-88561f6"
$frames=Join-Path $env:TEMP "sky-arena-study-1229\train"
$env:SPATIAL_FRAMES=$frames
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:PYTHONPATH="$env:SONIC_PRO_LAB\extra;$env:TEMP\sky-sonic-lab\pydeps;$PWD\.venv\Lib\site-packages;$PWD\packaging\ppocr\.venv\Lib\site-packages;$d"
if ($Device -ne 'cpu') {
  $providerRoot=Join-Path $env:SPATIAL_CACHE $Device
  if (!(Test-Path -LiteralPath "$providerRoot\onnxruntime")) {throw "Missing $Device runtime in $providerRoot"}
  $env:PYTHONPATH="$providerRoot;$env:PYTHONPATH"
}
if ($Device -eq 'cuda') {
  if (!(Test-Path -LiteralPath "$CudaLib\cudnn64_9.dll")) {throw "Missing CUDA 12 and cuDNN 9 runtime in $CudaLib"}
  $env:PATH="$CudaLib;$env:PATH"
}
