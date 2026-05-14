import torch


DATASET_CRITERIA = {
    "TA": ["business", "checkin", "cleanliness", "location", "rooms", "service", "value"],
    "YM": ["story", "acting", "direction", "visuals"],
    "RB": ["appearance", "aroma", "palate", "taste"],
}


class Config(dict):

    def __init__(self, dataset="TA", data_path=".", processed_dir=None, **kwargs):
        super().__init__()
        dataset = dataset.upper()
        if dataset not in DATASET_CRITERIA:
            raise ValueError(f"Unknown dataset {dataset}. Choose from {list(DATASET_CRITERIA)}")

        self.dataset = dataset
        self.criteria = DATASET_CRITERIA[dataset]
        self.n_criteria = len(self.criteria)

        self.seed = kwargs.get("seed", 42)
        self.reproducibility = kwargs.get("reproducibility", True)
        self.device = kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_size = kwargs.get("embedding_size", 128)
        self.n_layers = kwargs.get("n_layers", 2)
        self.reg_weight = kwargs.get("reg_weight", 1e-4)
        self.ca_weight = kwargs.get("ca_weight", 0.05)
        self.rd_weight = kwargs.get("rd_weight", 0.1)
        self.rd_topk = kwargs.get("rd_topk", 10)
        self.epochs = kwargs.get("epochs", 1000)
        self.train_batch_size = kwargs.get("train_batch_size", 1024)
        self.eval_batch_size = kwargs.get("eval_batch_size", 4096)
        self.learning_rate = kwargs.get("learning_rate", 1e-3)
        self.metrics = kwargs.get("metrics", ["Precision", "Recall", "NDCG"])
        self.topk = kwargs.get("topk", [5, 10])
        self.valid_metric = kwargs.get("valid_metric", "NDCG@10")

        base = processed_dir or f"semantic_cache/{dataset}"
        self.user_embeddings_path = kwargs.get(
            "user_embeddings_path", f"{base}/user/user_profiles_np_{dataset}.npy"
        )
        self.item_embeddings_path = kwargs.get(
            "item_embeddings_path", f"{base}/item/item_profiles_np_{dataset}.npy"
        )

        self.update({
            "model": "S2R_LMG",
            "dataset": dataset,
            "data_path": data_path,
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "load_col": {"inter": ["user_id", "item_id", "rating"]},
            "epochs": self.epochs,
            "train_batch_size": self.train_batch_size,
            "eval_batch_size": self.eval_batch_size,
            "learning_rate": self.learning_rate,
            "metrics": self.metrics,
            "topk": self.topk,
            "valid_metric": self.valid_metric,
            "device": self.device,
            "seed": self.seed,
            "reproducibility": self.reproducibility,
            "eval_args": {"split": {"RS": [0.7, 0.1, 0.2]}, "group_by": "user", "order": "RO", "mode": "full"},
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1, "alpha": 1.0, "dynamic": False, "candidate_num": 0},
        })

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("_"):
            self[name] = value
