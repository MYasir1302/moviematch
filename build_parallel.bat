@echo off
rem Build the Phase 3 parallel engine (OpenMP + MS-MPI) with MinGW-w64 g++.
rem Needs the MS-MPI SDK, which sets MSMPI_INC and MSMPI_LIB64. Run from the repository root:
rem     build_parallel.bat
setlocal
if not exist build mkdir build

if "%MSMPI_INC%"=="" (
  echo MSMPI_INC is not set. Install the MS-MPI SDK ^(msmpisdk.msi^) and open a new terminal.
  exit /b 1
)
if "%MSMPI_LIB64%"=="" (
  echo MSMPI_LIB64 is not set. Install the MS-MPI SDK ^(msmpisdk.msi^) and open a new terminal.
  exit /b 1
)

set CORE=engine\src\csr.cpp engine\src\linalg.cpp engine\src\io.cpp engine\src\als.cpp engine\src\recommend.cpp engine\src\partition.cpp
set PAR=engine\parallel\mm_engine.cpp engine\parallel\omp_als.cpp engine\parallel\omp_recommend.cpp
rem The trailing "." keeps a path that ends in a backslash from escaping the closing quote.
set FLAGS=-O2 -std=c++17 -Wall -Wextra -fopenmp -DMSMPI_NO_DEPRECATE_20 -Iengine\include -Iengine\parallel -I"%MSMPI_INC%." -I"%MSMPI_INC%x64"

echo Building mm_engine.exe ...
g++ %FLAGS% %CORE% %PAR% "%MSMPI_LIB64%msmpi.lib" -o build\mm_engine.exe
if errorlevel 1 goto :fail

echo.
echo Done. Try:
echo   mpiexec -n 4 build\mm_engine.exe train --data data\sample\ratings.csv --threads 2 --out models\par_sample
echo   python scripts\verify_parallel.py --data data\sample\ratings.csv
exit /b 0

:fail
echo Build failed.
exit /b 1
