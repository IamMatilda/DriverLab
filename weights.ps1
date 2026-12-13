param([switch]$Extra)
$ErrorActionPreference='Stop'
$app=$PSScriptRoot
& "$app/.venv/Scripts/python.exe" -X utf8 "$app/fetch_eye_model.py"
if ($LASTEXITCODE -ne 0) { throw "Could not verify the eye model." }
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

$specs=@(@('webnn/yolo11n/resolve/9c5acfdd74aaff2d0f47c51b878506361039a51f/onnx/yolo11n.onnx','yolo11n.onnx','7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1'),@('py-feat/l2cs/resolve/241076966f03b197773ce75d23adc60299473ccd/l2cs_gaze360_resnet50.safetensors','gaze.safetensors','75405bdc01f7086b3887280fe50c28a14bc62463a53fa749781e4a3cf98eca0e'))
if ($Extra) {
    $revision='giangndm/yolo11-onnx/resolve/8b180c762d5cf217886d16e64403508042207e4d/'
    $specs+=,@(($revision+'yolo11s_640.onnx?download=true'),'yolo11s_640.onnx','20a6bd8ba7c291e688a48233e35584284bff04decdd077193e5f60d2b7dd6f39')
    $specs+=,@(($revision+'yolo11m_640.onnx?download=true'),'yolo11m_640.onnx','559addb423c62f9c449aeb08e0ec4ffc23b43a0f50d0b3275108acdd6e00c893')
}
foreach($spec in $specs){
$path=Join-Path $app ("models/"+$spec[1])
if (!(Test-Path -LiteralPath $path) -or (Get-ModelSha256 $path) -ne $spec[2]) {
    Invoke-WebRequest -UseBasicParsing -Uri ('https://huggingface.co/'+$spec[0]) -OutFile $path -ErrorAction Stop
}
if ((Get-ModelSha256 $path) -ne $spec[2]) { throw "SHA-256 mismatch for $path" }
Write-Output $path
}
