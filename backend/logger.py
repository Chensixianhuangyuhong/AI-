"""
日志模块
优先使用 python-json-logger 输出 JSON 格式（便于日志收集系统接入），
如果未安装则回退到标准格式。
"""
import logging
import sys

try:
    from pythonjsonlogger.jsonlogger import JsonFormatter
    _USE_JSON = True
except ImportError:
    _USE_JSON = False


def setup_logger(name: str = "app") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # 防止重复添加 handler
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    if _USE_JSON:
        handler.setFormatter(
            JsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    logger.addHandler(handler)
    return logger


logger = setup_logger()
