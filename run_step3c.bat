@echo off
REM SpikeCheck - step 3c (models at about 77 percent + random forest). Type: run_step3c.bat
if not exist results mkdir results
cd results
python ..\step3c_matched_and_forest.py
if errorlevel 1 goto fail
cd ..
echo.
echo STEP 3C DONE. See results\step3c_report.json
exit /b 0
:fail
cd ..
echo.
echo A STEP FAILED. Copy the red text above and send it to your supervisor assistant.
exit /b 1
