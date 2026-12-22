@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Build and run the bit-for-bit check of the P40 kernels (run p40\build.bat once first).
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
set "BUILD=%~dp0..\build-p40"
set "CUDA_PATH=%ROOT%\CUDA"
for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%I"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%CUDA_PATH%\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake --build "%BUILD%" --target q8_p40_parity --parallel 10 || exit /b 1
if "%~1"=="build" exit /b 0
"%BUILD%\q8_p40_parity.exe"
