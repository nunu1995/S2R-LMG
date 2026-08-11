import json
import os
import pandas as pd
from utils.graph_utils import save_inter_file


class DataPreprocessor:

    def __init__(self, input_file, output_dir, criteria, dataset="TA"):
        self.input_file = input_file
        self.output_dir = output_dir
        self.criteria = list(criteria)
        self.dataset = dataset.upper()
        self.df_processed = None
        self.user_map = None
        self.item_map = None

    def load_data(self):
        df = pd.read_csv(self.input_file)
        canonical = {}
        for column in df.columns:
            key = column.strip().lower()
            if key in canonical:
                raise ValueError(f"Ambiguous columns after case normalization: {canonical[key]} and {column}")
            canonical[key] = column

        required = ["userid", "itemid", "overall"] + self.criteria
        missing = [name for name in required if name not in canonical]
        if missing:
            raise ValueError(
                f"Missing required columns: {missing}. Available columns: {list(df.columns)}"
            )

        rename_map = {
            canonical["userid"]: "user_id",
            canonical["itemid"]: "item_id",
            canonical["overall"]: "overall",
        }
        for criterion in self.criteria:
            rename_map[canonical[criterion]] = criterion

        self.df_processed = df.rename(columns=rename_map)[
            ["user_id", "item_id", "overall"] + self.criteria
        ].copy()

        if self.df_processed[["user_id", "item_id"]].duplicated().any():
            raise ValueError("Duplicate user-item interactions are not supported.")
        if self.df_processed[["user_id", "item_id", "overall"] + self.criteria].isnull().any().any():
            raise ValueError("Missing values are not supported in the required rating fields.")

    def filter_and_remap_ids(self, min_interactions=5):
        user_counts = self.df_processed["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        self.df_processed = self.df_processed[
            self.df_processed["user_id"].isin(valid_users)
        ].reset_index(drop=True)

        self.user_map = {
            old_id: new_id
            for new_id, old_id in enumerate(sorted(self.df_processed["user_id"].unique()))
        }
        self.item_map = {
            old_id: new_id
            for new_id, old_id in enumerate(sorted(self.df_processed["item_id"].unique()))
        }
        self.df_processed["user_id"] = self.df_processed["user_id"].map(self.user_map)
        self.df_processed["item_id"] = self.df_processed["item_id"].map(self.item_map)

    def split_data(self, train_ratio=0.7, val_ratio=0.1):
        train_list, val_list, test_list = [], [], []
        for _, group in self.df_processed.groupby("user_id", sort=True):
            group = group.sample(frac=1.0, random_state=42).reset_index(drop=True)
            n = len(group)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
            if train_end == 0:
                raise ValueError("Every user must have at least one training interaction.")
            train_list.append(group.iloc[:train_end])
            val_list.append(group.iloc[train_end:val_end])
            test_list.append(group.iloc[val_end:])

        train_data = pd.concat(train_list, ignore_index=True)
        val_data = pd.concat(val_list, ignore_index=True)
        test_data = pd.concat(test_list, ignore_index=True)
        return train_data, val_data, test_data

    def export_benchmark_files(self, train_data, val_data, test_data):
        dataset_dir = os.path.join(self.output_dir, self.dataset)
        os.makedirs(dataset_dir, exist_ok=True)
        save_inter_file(
            train_data,
            os.path.join(dataset_dir, f"{self.dataset}.train.inter"),
            self.criteria,
        )
        save_inter_file(
            val_data,
            os.path.join(dataset_dir, f"{self.dataset}.valid.inter"),
            self.criteria,
        )
        save_inter_file(
            test_data,
            os.path.join(dataset_dir, f"{self.dataset}.test.inter"),
            self.criteria,
        )

    def export_train_only_raw(self, train_data):
        out_dir = os.path.join(self.output_dir, "unprocess_train_dataset")
        os.makedirs(out_dir, exist_ok=True)
        raw = train_data.rename(columns={"user_id": "UserID", "item_id": "ItemID"}).copy()
        out_file = os.path.join(out_dir, f"{self.dataset}.tr.raw.txt")
        raw[["UserID", "ItemID", "overall"] + self.criteria].to_csv(out_file, index=False)
        return out_file

    def save_id_maps(self):
        user_map = {str(key): int(value) for key, value in self.user_map.items()}
        item_map = {str(key): int(value) for key, value in self.item_map.items()}
        with open(os.path.join(self.output_dir, f"{self.dataset}_id_maps.json"), "w", encoding="utf-8") as f:
            json.dump(
                {"user_map": user_map, "item_map": item_map},
                f,
                ensure_ascii=False,
            )

    def preprocess(self):
        os.makedirs(self.output_dir, exist_ok=True)
        self.load_data()
        self.filter_and_remap_ids()
        train_data, val_data, test_data = self.split_data()
        self.export_benchmark_files(train_data, val_data, test_data)
        train_raw_file = self.export_train_only_raw(train_data)
        self.save_id_maps()
        return train_raw_file


def preprocess_data(input_file, output_dir, criteria, dataset="TA"):
    preprocessor = DataPreprocessor(input_file, output_dir, criteria, dataset=dataset)
    return preprocessor.preprocess()
