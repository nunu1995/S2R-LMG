import argparse
import json
import pandas as pd


def preprocess_and_add_labels(user_profiles_path, item_profiles_path, train_rating_file_path, user_output_path, item_output_path):
    """Add train-only average labels to generated profiles.

    IMPORTANT: train_rating_file_path must be a train-only file, e.g. RB.tr.raw.txt.
    Passing the full unsplit rating file may cause information leakage.
    """
    df = pd.read_csv(train_rating_file_path)
    user_label_dict = df.groupby('UserID')['overall'].mean().to_dict()
    item_label_dict = df.groupby('ItemID')['overall'].mean().to_dict()

    with open(user_profiles_path, 'r', encoding='utf-8') as f:
        user_data = json.load(f)
    for user in user_data:
        user_id_str = user.get('UserID') or user.get('entity_id')
        try:
            user['label'] = float(user_label_dict.get(int(user_id_str), 0.0))
        except Exception:
            user['label'] = 0.0

    with open(item_profiles_path, 'r', encoding='utf-8') as f:
        item_data = json.load(f)
    for item in item_data:
        item_id_str = item.get('ItemID') or item.get('entity_id')
        try:
            item['label'] = float(item_label_dict.get(int(item_id_str), 0.0))
        except Exception:
            item['label'] = 0.0

    with open(user_output_path, 'w', encoding='utf-8') as f:
        json.dump(user_data, f, ensure_ascii=False, indent=2)
    with open(item_output_path, 'w', encoding='utf-8') as f:
        json.dump(item_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add train-only labels to user and item profiles")
    parser.add_argument('--user_profiles_path', required=True)
    parser.add_argument('--item_profiles_path', required=True)
    parser.add_argument('--train_rating_file_path', required=True, help='Train-only raw rating file, not full data')
    parser.add_argument('--user_output_path', required=True)
    parser.add_argument('--item_output_path', required=True)
    args = parser.parse_args()
    preprocess_and_add_labels(args.user_profiles_path, args.item_profiles_path, args.train_rating_file_path, args.user_output_path, args.item_output_path)
