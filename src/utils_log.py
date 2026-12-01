import logging
import sys
from datetime import datetime
from pathlib import Path

# 自动定位到项目根目录：.../experiment
BASE_DIR = Path(__file__).resolve().parent.parent


def get_logger(name: str, log_dir: Path = None, log_filename: str = None) -> logging.Logger:
    """
    创建同时输出到控制台和本地 .log 文件的 Logger，
    每条日志均带精确时间戳（符合课程要求）。
    """
    if log_dir is None:
        log_dir = BASE_DIR / "logs"
    else:
        log_dir = Path(log_dir)

    log_dir.mkdir(parents=True, exist_ok=True)

    if log_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{name}_{timestamp}.log"

    log_path = log_dir / log_filename

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. 文件输出（强制 UTF-8）
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 2. 控制台输出（兼容 Windows 编码）
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info(f"项目根目录: {BASE_DIR}")
    logger.info(f"日志文件已初始化: {log_path}")
    return logger