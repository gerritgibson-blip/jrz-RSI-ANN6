@echo off
REM Continual training over several domains, streamed in order. Edit the paths below.
REM Each domain can be a file, a folder (all text files inside) or a glob like "data\code\*.py".
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat || (echo Run scripts\setup_windows.bat first. & exit /b 1)
pcdlm train data\domain1 data\domain2 data\domain3 --out runs\continual --preset small --B 16 --T 64 --eval data\heldout1.txt data\heldout2.txt %*
