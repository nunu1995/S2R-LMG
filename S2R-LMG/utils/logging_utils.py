import logging
import os


def init_logger(config):
    logger = logging.getLogger()
    if logger.hasHandlers():
        return logger

    log_level = str(config["state"]).upper()
    if not hasattr(logging, log_level):
        raise ValueError(f"Unknown logging level: {log_level}")
    level = getattr(logging, log_level)

    log_filename = f"{config["model"]}_{config["dataset"]}_training.log"
    os.makedirs("log", exist_ok=True)
    log_path = os.path.join("log", log_filename)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )

    logger = logging.getLogger()
    logger.info("Logger initialized. Log file: %s", log_path)
    return logger
