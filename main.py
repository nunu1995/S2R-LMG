import argparse
from config import Config, DATASET_CRITERIA
from data.preprocess import preprocess_data
from train.trainer import initialize_trainer, train_and_evaluate
from utils.logging_utils import init_logger
from utils.seed_utils import init_seed


def main(args):
    dataset = args.dataset.upper()
    if dataset not in DATASET_CRITERIA:
        raise ValueError(f"Unknown dataset '{dataset}'. Supported: {list(DATASET_CRITERIA)}")

    criteria = DATASET_CRITERIA[dataset]
    train_raw_file = preprocess_data(
        input_file=args.input_file,
        output_dir=args.output_folder,
        criteria=criteria,
        dataset=dataset,
    )

    data_path = args.data_path if args.data_path is not None else args.output_folder
    config_kwargs = {
        "embedding_size": args.embedding_size,
        "n_layers": args.n_layers,
        "ca_weight": args.ca_weight,
        "rd_weight": args.rd_weight,
        "rd_topk": args.rd_topk,
        "learning_rate": args.learning_rate,
        "high_rating_threshold": args.high_rating_threshold,
    }
    if args.user_embeddings_path is not None:
        config_kwargs["user_embeddings_path"] = args.user_embeddings_path
    if args.item_embeddings_path is not None:
        config_kwargs["item_embeddings_path"] = args.item_embeddings_path
    if args.user_embedding_ids_path is not None:
        config_kwargs["user_embedding_ids_path"] = args.user_embedding_ids_path
    if args.item_embedding_ids_path is not None:
        config_kwargs["item_embedding_ids_path"] = args.item_embedding_ids_path
    if args.user_embedding_criteria_path is not None:
        config_kwargs["user_embedding_criteria_path"] = args.user_embedding_criteria_path
    if args.item_embedding_criteria_path is not None:
        config_kwargs["item_embedding_criteria_path"] = args.item_embedding_criteria_path

    config = Config(
        dataset=dataset,
        data_path=data_path,
        semantic_dir=args.semantic_dir,
        **config_kwargs,
    )

    init_seed(config["seed"], config["reproducibility"])
    logger = init_logger(config)
    logger.info("Dataset: %s", dataset)
    logger.info("Criteria: %s", criteria)
    logger.info("Device: %s", config["device"])
    logger.info("Train-only profile source: %s", train_raw_file)
    logger.info("Initializing trainer and dataloaders...")

    trainer, train_data, valid_data, test_data = initialize_trainer(config)
    logger.info("Training and evaluating S2R-LMG...")
    test_result = train_and_evaluate(trainer, train_data, valid_data, test_data)
    logger.info("Final test result: %s", test_result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate S2R-LMG")
    parser.add_argument("--dataset", choices=["TA", "YM", "RB", "ta", "ym", "rb"], required=True)
    parser.add_argument("--input_file", required=True, help="Raw multi-criteria CSV file.")
    parser.add_argument("--output_folder", required=True, help="Parent directory for RecBole benchmark files.")
    parser.add_argument("--data_path", default=None, help="RecBole data_path. Defaults to --output_folder.")
    parser.add_argument("--semantic_dir", default=None, help="Root containing criterion-specific semantic embeddings.")

    parser.add_argument("--user_embeddings_path", default=None)
    parser.add_argument("--item_embeddings_path", default=None)
    parser.add_argument("--user_embedding_ids_path", default=None)
    parser.add_argument("--item_embedding_ids_path", default=None)
    parser.add_argument("--user_embedding_criteria_path", default=None)
    parser.add_argument("--item_embedding_criteria_path", default=None)

    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--ca_weight", type=float, default=0.05)
    parser.add_argument("--rd_weight", type=float, default=0.1)
    parser.add_argument("--rd_topk", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--high_rating_threshold", type=float, default=3.0)
    main(parser.parse_args())
