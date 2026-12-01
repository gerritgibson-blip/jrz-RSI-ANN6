@echo off
REM Downloads Tiny Shakespeare, checks the install, trains for one pass, then samples text.
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat || (echo Run scripts\setup_windows.bat first. & exit /b 1)
pcdlm selftest || exit /b 1
if not exist data\shakespeare.txt pcdlm fetch-sample --dest data\shakespeare.txt
pcdlm train data\shakespeare.txt --out runs\demo --B 16 --T 128 --eval data\shakespeare.txt --max_bytes 1000000
pcdlm generate runs\demo\checkpoint.pt "ROMEO:" --length 400
