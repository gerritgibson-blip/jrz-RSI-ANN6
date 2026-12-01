@echo off
REM Build dist\pcdlm\pcdlm.exe with PyInstaller (run scripts\setup_windows.bat first).
cd /d "%~dp0"
call ..\.venv\Scripts\activate.bat || (echo Run scripts\setup_windows.bat first. & exit /b 1)
python -m pip install "pyinstaller>=6.6" || exit /b 1
pyinstaller --noconfirm --distpath ..\dist --workpath ..\build pcdlm.spec || exit /b 1
..\dist\pcdlm\pcdlm.exe selftest
echo.
echo Built: dist\pcdlm\pcdlm.exe   (copy the whole dist\pcdlm folder to move it)
