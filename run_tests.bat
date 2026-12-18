@echo off
rem Run every MovieMatch test from the repository root (Phase 5). Build both engines first.
setlocal
set FAILED=0

echo === 1/4 Engine unit tests ===
build\test_engine.exe || set FAILED=1

echo.
echo === 2/4 Bad inputs and edge cases ===
python -m unittest tests.test_cli -v || set FAILED=1

echo.
echo === 3/4 Parallel results match serial (sample data) ===
python scripts\verify_parallel.py --data data\sample\ratings.csv --configs 1x1,2x1,4x1,1x2,2x2 || set FAILED=1

echo.
echo === 4/4 Web app end to end ===
python -m unittest tests.test_app -v || set FAILED=1

echo.
if %FAILED%==0 (echo ALL TESTS PASSED) else (echo SOME TESTS FAILED: see above)
exit /b %FAILED%
