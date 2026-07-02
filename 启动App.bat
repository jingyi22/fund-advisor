@echo off
title 投资智能助手
cd /d "%~dp0"

:: 清理旧的 pyc 缓存，避免模块导入错误
for /r . %%d in (__pycache__) do (
    if exist "%%d" rd /s /q "%%d" 2>nul
)

echo 正在启动投资智能助手...
echo 浏览器将自动打开 http://localhost:8501
echo 关闭此窗口即可停止 App
echo.

:: -B 禁止生成 pyc，确保每次加载最新代码
"D:\Users\elenalu\AppData\Local\Programs\Python\Python313\python.exe" -B -m streamlit run app.py
pause
