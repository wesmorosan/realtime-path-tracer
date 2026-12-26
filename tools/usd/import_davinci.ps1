<#
Converts NVIDIA's "Da Vinci's Workshop" for the renderer. Needs Blender 4.1 and Python 3 with numpy and Pillow.

    powershell -ExecutionPolicy Bypass -File tools\usd\import_davinci.ps1 -Zip <Distributable_2023_Davinci_v2.zip> -Work <folder with 15 GB of space>

Every step is skipped when its result exists already, so an interrupted run can simply be started again.
The scene belongs to NVIDIA. Its license allows noncommercial use only and has to accompany every copy, including the converted file.
#>
param(
    [Parameter(Mandatory)][string]$Zip,
    [Parameter(Mandatory)][string]$Work,
    [string]$Out,
    [string]$Blender = "$env:ProgramFiles\Blender Foundation\Blender 4.1",
    [string]$Python = 'py'
)
$ErrorActionPreference = 'Stop'
if (-not $Out) { $Out = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'src\models\davinci\davinci.rts' }
$name = 'Distributable_2023_Davinci'
$panorama = "$name/asset/environment/SkydomeProjection/pub/material/render/texture/DaVinci_BackdropPanoC.0100.exr"
$bpy = "$Blender\4.1\python\bin\python.exe"
$dlls = "$Blender\blender.shared"
$stage = "$Work\stage\$name"
$version = @(if ($Python -eq 'py') { '-3' })      # the Windows launcher picks the version
function Step([string]$what, [scriptblock]$run) {
    Write-Host "== $what"
    & $run
    if ($LASTEXITCODE) { throw "$what failed" }
}
if (-not (Test-Path $bpy)) { throw "Blender was not found in $Blender. Name its folder with -Blender" }
New-Item -ItemType Directory -Force $Work, (Split-Path $Out) | Out-Null

if (-not (Test-Path "$Work\stage.done")) {
    Step 'Unpacking the scene description (about 5 minutes)' { & $Python @version "$PSScriptRoot\unpack_stage.py" $Zip "$Work\stage" $panorama }
    New-Item -ItemType File "$Work\stage.done" | Out-Null
}
if (-not (Test-Path "$Work\raw\scene.json")) {
    Step 'Converting the geometry (about 20 minutes)' {
        & $bpy "$PSScriptRoot\extract_usd.py" "$stage\shot\rt\rt_010\rt_010_base.usda" "$Work\raw" $dlls "--root=$stage" --skip=SkydomeProjection --skip=/geo/Camera --most=400000 --grain=5
    }
}
if (-not (Test-Path "$Work\sky.npy")) {
    Step 'Converting the sky' {
        & $bpy "$PSScriptRoot\make_sky.py" "$Work\stage\$($panorama -replace '/', '\')" "$Work\sky.npy" $dlls --scale=512 --turn=66 --sun=0.551,0.296,-0.781 --sunlight=6400
    }
}
Step 'Packing textures and geometry (up to 30 minutes the first time)' {
    & $Python @version "$PSScriptRoot\pack_scene.py" "$Work\raw" $Zip "$name/" "$Work\sky.npy" $Out --max=512 --swap=/render/:/renderLow/ --no-lights --glow=0.08 --exposure=140 '--view=Workshop,1.5,1.6,-0.6,1,-0.08,0.75,0.6'
}
Write-Host "`nDone. Open it with: src\rtrt.exe `"$((Resolve-Path $Out).Path)`""
