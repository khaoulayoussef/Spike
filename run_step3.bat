@echo off
REM SpikeCheck - step 3 (train SNN and MLP). Needs torch. Type: run_step3.bat
if not exist results mkdir results
python check_gpu.py
if errorlevel 1 goto fail
cd results
python ..\step3_train_models.py
if errorlevel 1 goto fail2
python ..\make_charts.py
if errorlevel 1 goto fail2
cd ..
echo.
echo STEP 3 DONE. See the folder "results".
exit /b 0
:fail2
cd ..
:fail
echo.
echo A STEP FAILED. Copy the red text above and send it to your supervisor assistant.
exit /b 1
