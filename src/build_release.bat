@echo off
rem Command-line build without opening Visual Studio: shaders, then rtrt.exe next to this file.
setlocal
cd /d "%~dp0"
if defined VSCMD_VER goto ready
set "VSWHERE=%SystemDrive%\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%I in (`call "%VSWHERE%" -latest -property installationPath`) do set "VSROOT=%%I"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
:ready
if not exist spv\rt mkdir spv\rt
for %%S in (shaders\rt\*.comp) do (
  "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 -O -o "spv\rt\%%~nS.spv" "%%S" || exit /b 1
)
if not exist build mkdir build
set INC=/I "%VULKAN_SDK%\Include" /I ..\libs\glfw\include /I ..\libs\imgui /I ..\libs\assimp\include /I ..\libs\glm /I ..\libs
set OPT=/nologo /MP4 /O2 /MD /EHsc /std:c++17 /W3 /wd4244 /wd4267 /wd4305 /DWIN64 /DNDEBUG /D_CONSOLE /D_CRT_SECURE_NO_WARNINGS
set SRC=main.cpp extensions_vk.cpp
set GUI=..\libs\imgui\backends\imgui_impl_glfw.cpp ..\libs\imgui\backends\imgui_impl_vulkan.cpp ..\libs\imgui\imgui.cpp ..\libs\imgui\imgui_draw.cpp ..\libs\imgui\imgui_widgets.cpp ..\libs\imgui\imgui_tables.cpp
if "%1"=="rt" (cl %OPT% %INC% /c /Fobuild\ main.cpp rt\*.cpp || exit /b 1) else (cl %OPT% %INC% /c /Fobuild\ %SRC% rt\*.cpp %GUI% || exit /b 1)
copy /y ..\libs\assimp\64\*.dll . >nul
link /nologo /out:rtrt.exe build\*.obj "%VULKAN_SDK%\Lib\vulkan-1.lib" ..\libs\assimp\64\assimp.lib ..\libs\glfw\lib\glfw3.lib user32.lib gdi32.lib shell32.lib advapi32.lib ole32.lib comdlg32.lib
