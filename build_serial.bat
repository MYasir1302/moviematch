@echo off
rem Build the Phase 2 serial engine and its tests with MinGW-w64 g++ (no CMake needed),
rem then run the unit tests. Run from the repository root:  build_serial.bat
setlocal
if not exist build mkdir build

set SRC=engine\src\csr.cpp engine\src\linalg.cpp engine\src\io.cpp engine\src\als.cpp engine\src\recommend.cpp engine\src\partition.cpp
set FLAGS=-O2 -std=c++17 -Wall -Wextra -Iengine\include

echo Building mm_serial.exe ...
g++ %FLAGS% %SRC% engine\serial\mm_serial.cpp -o build\mm_serial.exe
if errorlevel 1 goto :fail

echo Building test_engine.exe ...
g++ %FLAGS% %SRC% engine\tests\test_engine.cpp -o build\test_engine.exe
if errorlevel 1 goto :fail

echo Running unit tests ...
build\test_engine.exe
if errorlevel 1 goto :fail

echo.
echo Done. Try:  build\mm_serial.exe train --data data\sample\ratings.csv --out models\sample
exit /b 0

:fail
echo Build or tests failed.
exit /b 1
