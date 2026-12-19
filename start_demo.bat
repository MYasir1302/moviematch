@echo off
rem MovieMatch one-click start: first run sets up the database and trains a model,
rem later runs just start the web app and open the browser.
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist build\mm_engine.exe (
  echo build\mm_engine.exe is missing. Run build_parallel.bat first ^(see the user manual^).
  pause
  exit /b 1
)
python -c "import flask" 2>nul
if errorlevel 1 (
  echo Installing Flask ...
  python -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
)

rem Exit code 0 means the database exists and has movies.
python -c "import sqlite3,sys; c=sqlite3.connect(r'instance\moviematch.sqlite3'); sys.exit(0 if c.execute('select count(*) from movies').fetchone()[0] else 1)" 2>nul
if errorlevel 1 call :setup
if errorlevel 1 goto :fail

echo.
echo Starting MovieMatch at http://127.0.0.1:5000  (close this window or press Ctrl+C to stop)
rem Open the browser two seconds from now, once the server is listening.
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:5000"
python run.py
exit /b 0

:setup
echo First run: creating the database.
if exist data\movielens\ml-1m\ratings.dat (
  set RATINGS=data\movielens\ml-1m\ratings.dat
  set MOVIES=data\movielens\ml-1m\movies.dat
  echo Using MovieLens 1M.
) else (
  set RATINGS=data\sample\ratings.csv
  set MOVIES=data\sample\movies.csv
  echo MovieLens 1M not found in data\movielens\ml-1m; using the small synthetic sample instead.
)
:askpw
set ADMINPW=
set /p ADMINPW=Choose a password for the admin account (8 or more characters):
if "%ADMINPW%"=="" goto :askpw
python scripts\setup_app.py --ratings %RATINGS% --movies %MOVIES% --admin-password "%ADMINPW%" --train 4x2
exit /b %errorlevel%

:fail
echo Something went wrong; see the messages above and the Troubleshooting section of the user manual.
pause
exit /b 1
