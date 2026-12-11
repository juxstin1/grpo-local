@echo off
cd /d C:\Users\juxxs\vllm\grpo-local
:wait
findstr /C:"[ops] exit" runs\ops\overnight-1012.log >nul 2>&1 || (timeout /t 30 /nobreak >nul & goto wait)
echo [batch3] start
node ops\bionic_drive.mjs data\bionic-real\probe-batch3.json
echo [batch3] DONE

