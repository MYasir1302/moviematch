@echo off
rem Build MovieMatch and package it as release\MovieMatch_release.zip (Phase 7).
rem Run from the repository root with g++ and the MS-MPI SDK installed.
setlocal
cd /d "%~dp0"
set OUT=release\MovieMatch

echo === Building ===
call build_serial.bat || goto :fail
call build_parallel.bat || goto :fail

echo.
echo === Collecting files ===
if exist release rmdir /s /q release
mkdir "%OUT%\build"
copy /y build\mm_serial.exe "%OUT%\build\" >nul || goto :fail
copy /y build\mm_engine.exe "%OUT%\build\" >nul || goto :fail
copy /y build\test_engine.exe "%OUT%\build\" >nul || goto :fail

rem MinGW runtime DLLs, so the programs also start on a PC without MSYS2.
for /f "delims=" %%G in ('where g++ 2^>nul') do if not defined GPPDIR set "GPPDIR=%%~dpG"
for %%D in (libstdc++-6.dll libgcc_s_seh-1.dll libwinpthread-1.dll libgomp-1.dll) do (
  if exist "%GPPDIR%%%D" (copy /y "%GPPDIR%%%D" "%OUT%\build\" >nul) else (echo note: %%D not found next to g++)
)

rem robocopy returns 0-7 on success.
robocopy app "%OUT%\app" /E /XD __pycache__ >nul
if errorlevel 8 goto :fail
robocopy scripts "%OUT%\scripts" /E /XD __pycache__ >nul
if errorlevel 8 goto :fail
robocopy tests "%OUT%\tests" /E /XD __pycache__ >nul
if errorlevel 8 goto :fail
robocopy docs "%OUT%\docs" /E >nul
if errorlevel 8 goto :fail
robocopy data\sample "%OUT%\data\sample" /E >nul
if errorlevel 8 goto :fail
mkdir "%OUT%\data\movielens"
for %%F in (run.py requirements.txt README.md start_demo.bat run_tests.bat) do copy /y %%F "%OUT%\" >nul

rem MovieLens may not be redistributed without GroupLens's permission, so it is not packed.
(
echo Put the MovieLens datasets here, each extracted into its own folder:
echo   ml-1m\ratings.dat and ml-1m\movies.dat       ^(needed for the web app^)
echo   ml-100k\u.data, ml-10M100K\ratings.dat       ^(benchmarks only^)
echo Download them from https://grouplens.org/datasets/movielens/
) > "%OUT%\data\movielens\PUT_MOVIELENS_HERE.txt"

echo.
echo === Zipping ===
powershell -NoProfile -Command "Compress-Archive -Path 'release\MovieMatch' -DestinationPath 'release\MovieMatch_release.zip' -Force" || goto :fail
echo.
echo Done: release\MovieMatch_release.zip
echo On the demo PC: install the MS-MPI runtime and Python, unzip, add ml-1m to data\movielens, run start_demo.bat
exit /b 0

:fail
echo Release build failed.
exit /b 1
