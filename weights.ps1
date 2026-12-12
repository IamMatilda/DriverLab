$ErrorActionPreference='Stop'
$app=$PSScriptRoot
New-Item -ItemType Directory -Force -Path "$app/models" | Out-Null
$ProgressPreference='SilentlyContinue'
function Get-ModelSha256([string]$Path) {
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try {
            return [System.BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '')
        } finally {
            $sha.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
}

foreach($spec in @(@('webnn/yolo11n/resolve/9c5acfdd74aaff2d0f47c51b878506361039a51f/onnx/yolo11n.onnx','yolo11n.onnx','7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1'),@('py-feat/l2cs/resolve/241076966f03b197773ce75d23adc60299473ccd/l2cs_gaze360_resnet50.safetensors','gaze.safetensors','75405bdc01f7086b3887280fe50c28a14bc62463a53fa749781e4a3cf98eca0e'))){
$path=Join-Path $app ("models/"+$spec[1])
if (!(Test-Path -LiteralPath $path) -or (Get-ModelSha256 $path) -ne $spec[2]) {
    Invoke-WebRequest -UseBasicParsing -Uri ('https://huggingface.co/'+$spec[0]) -OutFile $path -ErrorAction Stop
}
if ((Get-ModelSha256 $path) -ne $spec[2]) { throw "SHA-256 mismatch for $path" }
Write-Output $path
}
