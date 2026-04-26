@echo off
chcp 65001 >nul
cd /d %~dp0

echo ========================================
echo   AI Companion 启动脚本
echo ========================================

REM 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 未找到 Python，请先安装 Python 3.9+
    pause
    exit /b 1
)

REM 检查 .env 文件
if not exist ".env" (
    echo [ERROR] .env 配置文件不存在！
    echo 请复制 .env.example 为 .env 并填入真实值。
    echo.
    if exist ".env.example" (
        echo 已自动复制配置文件...
        copy .env.example .env >nul
        echo [提示] 请打开 .env 文件填入 OPENAI_API_KEY 后重新运行。
    )
    pause
    exit /b 1
)

echo [OK] 环境检查通过，启动服务...
python start.py
pause
