"""
AI Companion 启动脚本
自动检查环境变量、创建目录、启动 uvicorn 服务
"""
import os
import sys
import socket

# ── 项目根目录 ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))


def check_env():
    """检查 .env 配置文件是否存在"""
    env_path = os.path.join(ROOT, ".env")
    env_example = os.path.join(ROOT, ".env.example")

    if not os.path.exists(env_path):
        print("=" * 50)
        print("[ERROR] .env 配置文件不存在！")
        print(f"请复制 {env_example} 为 .env 并填入真实值。")
        print("=" * 50)
        sys.exit(1)

    # 简单检查 OPENAI_API_KEY 是否为空
    from dotenv import dotenv_values
    env = dotenv_values(env_path)
    if not env.get("OPENAI_API_KEY"):
        print("=" * 50)
        print("[ERROR] OPENAI_API_KEY 未配置！")
        print("请在 .env 文件中填入你的 API Key。")
        print("=" * 50)
        sys.exit(1)


def ensure_dirs():
    """确保必要的目录存在"""
    for sub in ["data", "data/avatars", "backups"]:
        path = os.path.join(ROOT, sub)
        os.makedirs(path, exist_ok=True)


def find_free_port(start: int = 8000) -> int:
    """找到第一个可用端口"""
    for port in range(start, start + 100):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", port))
                return port
        except OSError:
            continue
    return start


def main():
    check_env()
    ensure_dirs()

    port = find_free_port(8000)
    host = "0.0.0.0"

    print("=" * 50)
    print("  🤖 AI Companion 后端服务")
    print("=" * 50)
    print(f"  API 地址：  http://localhost:{port}")
    print(f"  API 文档： http://localhost:{port}/docs")
    print(f"  停止服务：  Ctrl + C")
    print("=" * 50)

    import uvicorn
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
