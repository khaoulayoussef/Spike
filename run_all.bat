@echo off
REM SpikeCheck - runs every step done so far (checkpoint 1). Double-click or type: run_all.bat
if not exist results mkdir results
python download_data.py
if errorlevel 1 goto fail
cd results
python ..\step1_data_checks.py
if errorlevel 1 goto fail2
python ..\step2_project_is_valid.py
if errorlevel 1 goto fail2
python ..\make_charts.py
if errorlevel 1 goto fail2
cd ..
echo.
echo ALL DONE. See the folder "results".
exit /b 0
:fail2
cd ..
:fail
echo.
echo A STEP FAILED. Copy the red text above and send it to your supervisor assistant.
exit /b 1
