@echo off
rem Uninstall TueriLLM completely: programs, PATH entry, shortcuts, settings, logs and models.
rem Add --keep-models to keep downloaded models, --dry-run to only list.
"%~dp0tuerillm.exe" uninstall %*
echo.
pause
