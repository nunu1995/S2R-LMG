import os
import numpy as np
import scipy.sparse as sp
import torch


def construct_co_occurrence_matrix(data, criteria, threshold=0.6):
    """Construct criterion--criterion co-occurrence matrix from TRAIN data only."""
    n_criteria = len(criteria)
    co_matrix = np.zeros((n_criteria, n_criteria), dtype=np.float32)
    for i, cri_i in enumerate(criteria):
        mask_i = data[cri_i] >= threshold
        total_occurrences = mask_i.sum()
        if total_occurrences == 0:
            continue
        for j, cri_j in enumerate(criteria):
            if i == j:
                continue
            co_occurrences = ((data[cri_i] >= threshold) & (data[cri_j] >= threshold)).sum()
            co_matrix[i, j] = co_occurrences / max(total_occurrences, 1)
    return co_matrix


def save_inter_file(data, output_file):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    inter_data = data.copy()
    inter_data.rename(
        columns={
            'user_id': 'user_id:token',
            'item_id': 'item_id:token',
            'rating': 'rating:float',
        },
        inplace=True,
    )
    inter_data[['user_id:token', 'item_id:token', 'rating:float']].to_csv(
        output_file, index=False, sep='\t'
    )


def build_user_item_matrix(data, user_col='user_id', item_col='item_id'):
    users = data[user_col].values.astype(np.int64)
    items = data[item_col].values.astype(np.int64)
    n_users = users.max() + 1
    n_items = items.max() + 1
    vals = np.ones(len(users), dtype=np.float32)
    return sp.coo_matrix((vals, (users, items)), shape=(n_users, n_items))


def build_item_criterion_matrix(data, item_col='item_id', criteria=None):
    if criteria is None:
        raise ValueError("criteria must be provided")
    items = data[item_col].values.astype(np.int64)
    n_items = items.max() + 1
    n_criteria = len(criteria)
    group = data.groupby(item_col)
    rows, cols, vals = [], [], []
    for item_id, df_item in group:
        var_list = []
        for cri in criteria:
            v = df_item[cri].var()
            if np.isnan(v): v = 0.0
            var_list.append(v)
        var_arr = np.array(var_list, dtype=np.float32)
        var_sum = var_arr.sum()
        var_arr = np.ones_like(var_arr) / n_criteria if var_sum <= 0 else var_arr / var_sum
        for c_idx, w in enumerate(var_arr):
            if w > 0:
                rows.append(item_id); cols.append(c_idx); vals.append(w)
    if not rows:
        return sp.coo_matrix((n_items, n_criteria), dtype=np.float32)
    return sp.coo_matrix((np.array(vals, dtype=np.float32), (np.array(rows), np.array(cols))), shape=(n_items, n_criteria))


def normalize_adjacency_matrix_s2r(n_users, n_items, n_criteria, user_item_matrix, item_criterion_matrix, add_self_loop=True):
    n_total = n_users + n_items + n_criteria
    ui = user_item_matrix.tocoo()
    ui_row = ui.row
    ui_col = ui.col + n_users
    rows = np.concatenate([ui_row, ui_col])
    cols = np.concatenate([ui_col, ui_row])
    vals = np.ones(len(rows), dtype=np.float32)

    ic = item_criterion_matrix.tocoo()
    ic_row = ic.row + n_users
    ic_col = ic.col + n_users + n_items
    rows = np.concatenate([rows, ic_row, ic_col])
    cols = np.concatenate([cols, ic_col, ic_row])
    vals = np.concatenate([vals, ic.data.astype(np.float32), ic.data.astype(np.float32)])

    if add_self_loop:
        self_ids = np.arange(n_total, dtype=np.int64)
        rows = np.concatenate([rows, self_ids])
        cols = np.concatenate([cols, self_ids])
        vals = np.concatenate([vals, np.ones(n_total, dtype=np.float32)])

    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n_total, n_total))
    row_sum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.zeros_like(row_sum, dtype=np.float32)
    nonzero = row_sum > 0
    d_inv_sqrt[nonzero] = np.power(row_sum[nonzero], -0.5)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj = (D_inv_sqrt @ adj @ D_inv_sqrt).tocoo()
    indices = torch.stack([torch.from_numpy(norm_adj.row).long(), torch.from_numpy(norm_adj.col).long()], dim=0)
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, torch.Size(norm_adj.shape)).coalesce()


# Backward-compatible name used by model/s2r_lmg.py
normalize_adjacency_matrix = normalize_adjacency_matrix_s2r
