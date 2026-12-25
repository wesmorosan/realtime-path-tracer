@echo off
rem Builds and runs the tests of the scene importer. They need no graphics card.
setlocal
cd /d "%~dp0"
if defined VSCMD_VER goto ready
set "VSWHERE=%SystemDrive%\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%I in (`call "%VSWHERE%" -latest -property installationPath`) do set "VSROOT=%%I"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
:ready
if not exist ..\build\tests mkdir ..\build\tests
cl /nologo /MP4 /O2 /MD /EHsc /std:c++17 /W3 /wd4244 /wd4267 /wd4305 /DWIN64 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /I "%VULKAN_SDK%\Include" /I ..\..\libs\assimp\include /I ..\..\libs\glm /I ..\..\libs /Fo..\build\tests\ /Fe..\build\tests\import_tests.exe import_tests.cpp ..\rt\scene_import.cpp ..\rt\import_textures.cpp ..\rt\daylight.cpp ..\rt\framing.cpp ..\rt\blender.cpp ..\..\libs\assimp\64\assimp.lib || exit /b 1
copy /y ..\..\libs\assimp\64\*.dll ..\build\tests >nul
..\build\tests\import_tests.exe %*
