import logging
import os


def init_logger(config):
    logger = logging.getLogger()
    if logger.hasHandlers():
        return logger

    log_level = getattr(config, "log_level", "INFO").upper()
    level = getattr(logging, log_level, logging.INFO)

    model_name = getattr(config, "model", "S2R-LMG")
    dataset_name = getattr(config, "dataset", "dataset")
    log_filename = f"{model_name}_{dataset_name}_training.log"

    os.makedirs("log", exist_ok=True)
    log_path = os.path.join("log", log_filename)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger()
    logger.info(f"Logger initialized. Log file: {log_path}")

    return logger
