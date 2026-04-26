"""
环境变量配置模块
使用 pydantic-settings 从 .env 文件加载配置，启动时校验必填项
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置，字段定义与优先级：.env > 环境变量 > 默认值"""

    OPENAI_API_BASE: str = "https://api-inference.modelscope.cn/v1/"
    OPENAI_API_KEY: str  # 必填，无默认值
    CHAT_MODEL: str = "Qwen/Qwen3.5-35B-A3B"
    DAILY_LIMIT: int = 50

    class Config:
        env_file = ".env"


# 全局单例，模块加载时自动校验必填项
settings = Settings()
