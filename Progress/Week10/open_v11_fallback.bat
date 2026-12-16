@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not defined WEEK10_PYTHON set "WEEK10_PYTHON=python"
"%WEEK10_PYTHON%" -B -u policies\r27_v11_pre_torso_lab_fallback_20261215\start_simulation.py %*
endlocal
