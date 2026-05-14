import os
import json
import pandas as pd
from utils.graph_utils import construct_co_occurrence_matrix, save_inter_file


class DataPreprocessor:
    """Preprocess raw MCR data and export train/val/test splits.

    The train-only raw export (*.tr.raw.txt) should be used by the LLM profile
    pipeline to avoid validation/test leakage.
    """

    def __init__(self, input_file, output_dir, criteria, dataset="TA"):
        self.input_file = input_file
        self.output_dir = output_dir
        self.criteria = criteria
        self.dataset = dataset.upper()
        self.df_raw = None
        self.df_processed = None
        self.user_map = None
        self.item_map = None

    def load_data(self):
        self.df_raw = pd.read_csv(self.input_file)
        self.df_raw.rename(columns={'UserID': 'user_id', 'ItemID': 'item_id'}, inplace=True)

    def normalize_criteria(self):
        self.df_processed = self.df_raw.copy()
        for criterion in self.criteria:
            max_val = float(self.df_processed[criterion].max())
            if max_val > 0:
                self.df_processed[criterion] = self.df_processed[criterion] / max_val
        self.df_processed['rating'] = self.df_processed[self.criteria].sum(axis=1)

    def filter_and_remap_ids(self, min_interactions=5):
        user_counts = self.df_processed['user_id'].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        self.df_processed = self.df_processed[self.df_processed['user_id'].isin(valid_users)].reset_index(drop=True)
        self.user_map = {old_id: new_id for new_id, old_id in enumerate(sorted(self.df_processed['user_id'].unique()))}
        self.item_map = {old_id: new_id for new_id, old_id in enumerate(sorted(self.df_processed['item_id'].unique()))}
        self.df_processed['user_id'] = self.df_processed['user_id'].map(self.user_map)
        self.df_processed['item_id'] = self.df_processed['item_id'].map(self.item_map)

    def split_data(self, train_ratio=0.7, val_ratio=0.1):
        train_list, val_list, test_list = [], [], []
        for _, group in self.df_processed.groupby('user_id'):
            group = group.sample(frac=1.0, random_state=42).reset_index(drop=True)
            n = len(group)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
            train_list.append(group.iloc[:train_end])
            val_list.append(group.iloc[train_end:val_end])
            test_list.append(group.iloc[val_end:])
        return pd.concat(train_list), pd.concat(val_list), pd.concat(test_list)

    def export_train_only_raw(self, train_data):
        os.makedirs(os.path.join(self.output_dir, 'unprocess_train_dataset'), exist_ok=True)
        # Rename back to the profile pipeline's expected columns.
        raw = train_data.rename(columns={'user_id': 'UserID', 'item_id': 'ItemID'}).copy()
        out_file = os.path.join(self.output_dir, 'unprocess_train_dataset', f'{self.dataset}.tr.raw.txt')
        cols = ['UserID', 'ItemID', 'overall'] + self.criteria
        existing = [c for c in cols if c in raw.columns]
        raw[existing].to_csv(out_file, index=False)
        return out_file

    def preprocess(self):
        os.makedirs(self.output_dir, exist_ok=True)
        self.load_data()
        self.normalize_criteria()
        self.filter_and_remap_ids()
        train_data, val_data, test_data = self.split_data()
        co_matrix = construct_co_occurrence_matrix(train_data, self.criteria)
        save_inter_file(train_data, os.path.join(self.output_dir, 'train.inter'))
        save_inter_file(val_data, os.path.join(self.output_dir, 'val.inter'))
        save_inter_file(test_data, os.path.join(self.output_dir, 'test.inter'))
        train_raw_file = self.export_train_only_raw(train_data)
        with open(os.path.join(self.output_dir, 'id_maps.json'), 'w', encoding='utf-8') as f:
            json.dump({'user_map': self.user_map, 'item_map': self.item_map}, f, ensure_ascii=False)
        return co_matrix, train_raw_file


def preprocess_data(input_file, output_dir, criteria, dataset="TA"):
    preprocessor = DataPreprocessor(input_file, output_dir, criteria, dataset=dataset)
    return preprocessor.preprocess()
