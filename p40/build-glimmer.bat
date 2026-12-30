@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Build the Muse-Glimmer 1.5 engine (strata-glimmer) for Tesla P40 only (sm_61, CUDA 12.9).
rem   p40\build-glimmer.bat [jobs] [output folder name]
for %%I in ("%~dp0..") do set "SRC=%%~fI"
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
set "JOBS=%~1"
if not defined JOBS set "JOBS=10"
set "NAME=%~2"
if not defined NAME set "NAME=engine-p40-glimmer"
set "BUILD=%SRC%\build-p40-glimmer"
set "CUDA_PATH=%ROOT%\CUDA"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%I"
if not defined VS (echo Visual Studio C++ tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%CUDA_PATH%\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -S "%SRC%\engine\src\glimmer" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER="%CUDA_PATH:\=/%/bin/nvcc.exe" || exit /b 1
cmake --build "%BUILD%" --parallel %JOBS% || exit /b 1
set "OUT=%ROOT%\out\%NAME%"
if not exist "%OUT%" mkdir "%OUT%"
copy /y "%BUILD%\strata-glimmer.exe" "%OUT%\" >nul || exit /b 1
for %%F in (cublas64_12.dll cublasLt64_12.dll cudart64_12.dll) do if not exist "%OUT%\%%F" copy "%CUDA_PATH%\bin\%%F" "%OUT%\" >nul
"%OUT%\strata-glimmer.exe" --version
echo built: %OUT%
