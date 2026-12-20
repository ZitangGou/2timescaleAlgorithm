# 运行日志工具（原注释路径已弃用）
import logging
import os
import sys

def setup_logger(log_dir, log_name="simulation.log"):
    """
    配置 Logger：同时输出到文件和控制台

    Args:
        log_dir (str): 日志保存的文件夹路径
        log_name (str): 日志文件名，默认为 simulation.log

    Returns:
        logging.Logger: 配置好的 logger 对象
    """
    # 1. 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_name)

    # 2. 获取 logger 对象
    logger = logging.getLogger("SimLogger")
    logger.setLevel(logging.INFO)

    # 清除之前的 handler (防止在 notebook 中重复运行导致重复打印)
    if logger.hasHandlers():
        logger.handlers.clear()

    # 3. 设置格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # 4. 文件 Handler (写入文件)
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    # 5. 控制台 Handler (输出到屏幕)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    # 6. 添加 Handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
