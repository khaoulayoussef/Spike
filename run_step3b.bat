@echo off
REM SpikeCheck - step 3b (rule-based UCS detector). Needs scikit-ExSTraCS. Type: run_step3b.bat
if not exist results mkdir results
cd results
python ..\step3b_train_ucs.py
if errorlevel 1 goto fail
cd ..
echo.
echo STEP 3B DONE. See results\step3b_report.json
exit /b 0
:fail
cd ..
echo.
echo A STEP FAILED. Copy the red text above and send it to your supervisor assistant.
exit /b 1
