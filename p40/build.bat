@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Build this fork's engine for Tesla P40 only (sm_61, CUDA 12.9).
rem   p40\build.bat [jobs] [output folder name] [model shape: q4_lite = Qwen4 35B, flash_next = Qwen3.8 Flash-Next]
set "SRC=%~dp0.."
for %%I in ("%SRC%\..") do set "ROOT=%%~fI"
for %%I in ("%SRC%") do set "SRC=%%~fI"
set "JOBS=%~1"
if not defined JOBS set "JOBS=10"
set "NAME=%~2"
if not defined NAME set "NAME=engine-p40"
set "GEO=%~3"
if not defined GEO set "GEO=q4_lite"
set "BUILD=%SRC%\build-p40"
if not "%GEO%"=="q4_lite" set "BUILD=%SRC%\build-p40-%GEO%"
set "CUDA_PATH=%ROOT%\CUDA"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%I"
if not defined VS (echo Visual Studio C++ tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%CUDA_PATH%\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -S "%SRC%\engine" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_GEOMETRY=%GEO% ^
  -DCMAKE_CUDA_COMPILER="%CUDA_PATH:\=/%/bin/nvcc.exe" || exit /b 1
cmake --build "%BUILD%" --target strata --parallel %JOBS% || exit /b 1
set "OUT=%ROOT%\out\%NAME%"
if not exist "%OUT%" mkdir "%OUT%"
copy /y "%BUILD%\strata.exe" "%OUT%\" >nul || exit /b 1
for %%F in (cublas64_12.dll cublasLt64_12.dll cudart64_12.dll) do if not exist "%OUT%\%%F" copy "%CUDA_PATH%\bin\%%F" "%OUT%\" >nul
for %%F in (MSVCP140.dll VCRUNTIME140.dll VCRUNTIME140_1.dll) do if not exist "%OUT%\%%F" copy "%ROOT%\out\engine-q4-lite-0.1.77-cuda12-windows\%%F" "%OUT%\" >nul
"%OUT%\strata.exe" --geometry
echo built: %OUT%
