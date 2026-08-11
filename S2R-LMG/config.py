from recbole.config import Config as RecBoleConfig
from model.s2r_lmg import S2R_LMG


DATASET_CRITERIA = {
    "TA": ["business", "checkin", "cleanliness", "location", "rooms", "service", "value"],
    "YM": ["story", "acting", "direction", "visuals"],
    "RB": ["appearance", "aroma", "taste", "palate"],
}

DATASET_RATING_MAX = {
    "TA": 5.0,
    "YM": 5.0,
    "RB": 5.0,
}


class Config:

    def __new__(cls, dataset, data_path, semantic_dir=None, **kwargs):
        dataset = dataset.upper()
        if dataset not in DATASET_CRITERIA:
            raise ValueError(f"Unknown dataset {dataset}. Choose from {list(DATASET_CRITERIA)}")

        criteria = DATASET_CRITERIA[dataset]
        rating_max = float(kwargs.get("rating_max", DATASET_RATING_MAX[dataset]))
        high_rating_threshold = float(kwargs.get("high_rating_threshold", 3.0))
        ca_weight = float(kwargs.get("ca_weight", 0.05))
        rd_weight = float(kwargs.get("rd_weight", 0.1))
        rd_topk = int(kwargs.get("rd_topk", 10))

        if rd_topk <= 0:
            raise ValueError("rd_topk must be a positive integer.")
        if ca_weight < 0 or rd_weight < 0:
            raise ValueError("ca_weight and rd_weight must be non-negative.")
        if rating_max <= 0:
            raise ValueError("rating_max must be positive.")
        if not 0.0 <= high_rating_threshold <= rating_max:
            raise ValueError("high_rating_threshold must be within the rating scale.")

        base = semantic_dir or f"semantic_cache/{dataset}"
        config_dict = {
            "data_path": data_path,
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "load_col": {"inter": ["user_id", "item_id", "rating"] + criteria},
            "benchmark_filename": ["train", "valid", "test"],
            "epochs": int(kwargs.get("epochs", 1000)),
            "train_batch_size": int(kwargs.get("train_batch_size", 1024)),
            "eval_batch_size": int(kwargs.get("eval_batch_size", 4096)),
            "learning_rate": float(kwargs.get("learning_rate", 1e-3)),
            "metrics": kwargs.get("metrics", ["Precision", "Recall", "NDCG"]),
            "topk": kwargs.get("topk", [5, 10]),
            "valid_metric": kwargs.get("valid_metric", "NDCG@10"),
            "seed": int(kwargs.get("seed", 42)),
            "reproducibility": bool(kwargs.get("reproducibility", True)),
            "eval_args": {"order": "RO", "group_by": "user", "mode": "full"},
            "train_neg_sample_args": {
                "distribution": "uniform",
                "sample_num": 1,
                "alpha": 1.0,
                "dynamic": False,
                "candidate_num": 0,
            },
            "criteria": criteria,
            "n_criteria": len(criteria),
            "rating_max": rating_max,
            "high_rating_threshold": high_rating_threshold,
            "embedding_size": int(kwargs.get("embedding_size", 128)),
            "n_layers": int(kwargs.get("n_layers", 2)),
            "ca_weight": ca_weight,
            "rd_weight": rd_weight,
            "rd_topk": rd_topk,
            "user_embeddings_path": kwargs.get(
                "user_embeddings_path", f"{base}/user/user_profiles_np_{dataset}.npy"
            ),
            "item_embeddings_path": kwargs.get(
                "item_embeddings_path", f"{base}/item/item_profiles_np_{dataset}.npy"
            ),
            "user_embedding_ids_path": kwargs.get(
                "user_embedding_ids_path", f"{base}/user/user_profiles_np_{dataset}_ids.json"
            ),
            "item_embedding_ids_path": kwargs.get(
                "item_embedding_ids_path", f"{base}/item/item_profiles_np_{dataset}_ids.json"
            ),
            "user_embedding_criteria_path": kwargs.get(
                "user_embedding_criteria_path",
                f"{base}/user/user_profiles_np_{dataset}_criteria.json",
            ),
            "item_embedding_criteria_path": kwargs.get(
                "item_embedding_criteria_path",
                f"{base}/item/item_profiles_np_{dataset}_criteria.json",
            ),
        }
        return RecBoleConfig(model=S2R_LMG, dataset=dataset, config_dict=config_dict)
