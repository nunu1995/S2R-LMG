import argparse
import logging
from config import Config, DATASET_CRITERIA
from data.preprocess import preprocess_data
from train.trainer import initialize_trainer, train_and_evaluate
from utils.seed_utils import init_seed
from utils.logging_utils import init_logger


def main(args):
    dataset = args.dataset.upper()
    if dataset not in DATASET_CRITERIA:
        raise ValueError(f"Unknown dataset '{dataset}'. Supported: {list(DATASET_CRITERIA)}")
    criteria = DATASET_CRITERIA[dataset]

    logging.info("Preprocessing data...")
    co_matrix, train_raw_file = preprocess_data(
        input_file=args.input_file,
        output_dir=args.output_folder,
        criteria=criteria,
        dataset=dataset,
    )
    logging.info(f"Train-only raw file exported to: {train_raw_file}")

    config = Config(
        dataset=dataset,
        data_path=args.data_path,
        processed_dir=args.semantic_dir,
        user_embeddings_path=args.user_embeddings_path or None,
        item_embeddings_path=args.item_embeddings_path or None,
    )
    if args.user_embeddings_path:
        config.user_embeddings_path = args.user_embeddings_path
    if args.item_embeddings_path:
        config.item_embeddings_path = args.item_embeddings_path

    init_seed(config.seed, config.reproducibility)
    logger = init_logger(config)
    logger.info(f"Using dataset = {dataset}")
    logger.info(f"Criteria     = {criteria}")
    logger.info(f"Device       = {config.device}")
    logger.info("Initializing trainer and dataloaders...")
    trainer, train_data, valid_data, test_data = initialize_trainer(config, co_matrix)
    logger.info("Training and evaluating S2R-LMG...")
    test_result = train_and_evaluate(trainer, train_data, valid_data, test_data)
    logger.info("Final test result:")
    logger.info(test_result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Main training script for S2R-LMG")
    parser.add_argument('--dataset', type=str, default='TA', help="Dataset name: TA / YM / RB")
    parser.add_argument('--input_file', type=str, default='unprocess_dataset/multi_TA.csv')
    parser.add_argument('--output_folder', type=str, default='processed_TA')
    parser.add_argument('--data_path', type=str, default='.')
    parser.add_argument('--semantic_dir', type=str, default=None)
    parser.add_argument('--user_embeddings_path', type=str, default=None)
    parser.add_argument('--item_embeddings_path', type=str, default=None)
    main(parser.parse_args())
