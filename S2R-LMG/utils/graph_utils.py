import os

import numpy as np
import scipy.sparse as sp
import torch


def save_inter_file(data, output_file, criteria):
    directory = os.path.dirname(output_file)
    if directory:
        os.makedirs(directory, exist_ok=True)

    inter_data = data.copy()
    inter_data["rating"] = inter_data["overall"].astype(float)
    rename_map = {
        "user_id": "user_id:token",
        "item_id": "item_id:token",
        "rating": "rating:float",
    }
    for criterion in criteria:
        rename_map[criterion] = f"{criterion}:float"
    inter_data.rename(columns=rename_map, inplace=True)

    columns = ["user_id:token", "item_id:token", "rating:float"] + [
        f"{criterion}:float" for criterion in criteria
    ]
    inter_data[columns].to_csv(output_file, index=False, sep="\t")


def _to_torch_sparse(matrix):
    matrix = matrix.tocoo().astype(np.float32)
    indices = torch.tensor(np.vstack([matrix.row, matrix.col]), dtype=torch.long)
    values = torch.tensor(matrix.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, matrix.shape).coalesce()


def _normalize_relation_adjacency(adjacency):
    adjacency = adjacency.tocsr().astype(np.float32)
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree, dtype=np.float32)
    nonzero = degree > 0
    inv_sqrt[nonzero] = np.power(degree[nonzero], -0.5)
    d_inv_sqrt = sp.diags(inv_sqrt)
    normalized = d_inv_sqrt @ adjacency @ d_inv_sqrt
    return _to_torch_sparse(normalized)


def build_relation_adjacencies(
    n_users,
    n_items,
    n_criteria,
    user_ids,
    item_ids,
    criterion_ratings,
    rating_max,
    high_rating_threshold,
):
    user_ids = np.asarray(user_ids, dtype=np.int64)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    criterion_ratings = np.asarray(criterion_ratings, dtype=np.float32)

    if criterion_ratings.ndim != 2 or criterion_ratings.shape[1] != n_criteria:
        raise ValueError(
            f"criterion_ratings must have shape [num_interactions, {n_criteria}], "
            f"got {criterion_ratings.shape}."
        )
    if len(user_ids) != len(item_ids) or len(user_ids) != criterion_ratings.shape[0]:
        raise ValueError("User IDs, item IDs, and criterion ratings must have equal lengths.")
    if len(user_ids) == 0:
        raise ValueError("Training interactions cannot be empty.")
    if rating_max <= 0:
        raise ValueError("rating_max must be positive.")
    if not 0.0 <= high_rating_threshold <= rating_max:
        raise ValueError("high_rating_threshold must be within the rating scale.")
    if user_ids.min() < 0 or user_ids.max() >= n_users:
        raise ValueError("User IDs are outside the model user index range.")
    if item_ids.min() < 0 or item_ids.max() >= n_items:
        raise ValueError("Item IDs are outside the model item index range.")

    n_total = n_users + n_items + n_criteria
    item_offset = n_users
    criterion_offset = n_users + n_items

    normalized_ratings = criterion_ratings / float(rating_max)

    ui_weights = normalized_ratings.mean(axis=1)
    ui_item_nodes = item_ids + item_offset
    ui_rows = np.concatenate([user_ids, ui_item_nodes])
    ui_cols = np.concatenate([ui_item_nodes, user_ids])
    ui_vals = np.concatenate([ui_weights, ui_weights]).astype(np.float32)
    ui_adj = sp.coo_matrix((ui_vals, (ui_rows, ui_cols)), shape=(n_total, n_total))

    ic_rows = []
    ic_cols = []
    ic_vals = []
    for item_id in np.unique(item_ids):
        item_mask = item_ids == item_id
        variances = criterion_ratings[item_mask].var(axis=0)
        variance_sum = float(variances.sum())
        if variance_sum == 0.0:
            continue
        weights = variances / variance_sum
        for criterion_id, weight in enumerate(weights):
            if weight == 0.0:
                continue
            item_node = int(item_id) + item_offset
            criterion_node = criterion_id + criterion_offset
            ic_rows.extend([item_node, criterion_node])
            ic_cols.extend([criterion_node, item_node])
            ic_vals.extend([float(weight), float(weight)])
    ic_adj = sp.coo_matrix(
        (np.asarray(ic_vals, dtype=np.float32), (np.asarray(ic_rows, dtype=np.int64), np.asarray(ic_cols, dtype=np.int64))),
        shape=(n_total, n_total),
    )

    high = criterion_ratings >= float(high_rating_threshold)
    cc_rows = []
    cc_cols = []
    cc_vals = []
    for source in range(n_criteria):
        source_count = int(high[:, source].sum())
        if source_count == 0:
            continue
        for target in range(n_criteria):
            if source == target:
                continue
            joint_count = int((high[:, source] & high[:, target]).sum())
            if joint_count == 0:
                continue
            weight = joint_count / source_count
            cc_rows.append(source + criterion_offset)
            cc_cols.append(target + criterion_offset)
            cc_vals.append(weight)
    cc_adj = sp.coo_matrix(
        (np.asarray(cc_vals, dtype=np.float32), (np.asarray(cc_rows, dtype=np.int64), np.asarray(cc_cols, dtype=np.int64))),
        shape=(n_total, n_total),
    )

    return (
        _normalize_relation_adjacency(ui_adj),
        _normalize_relation_adjacency(ic_adj),
        _normalize_relation_adjacency(cc_adj),
    )
