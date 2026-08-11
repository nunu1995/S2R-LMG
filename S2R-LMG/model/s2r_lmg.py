import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.loss import BPRLoss
from recbole.utils import InputType
from model.projector import MLPProjector
from utils.graph_utils import build_relation_adjacencies


class S2R_LMG(GeneralRecommender):

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.criteria = list(config["criteria"])
        self.n_cri = int(config["n_criteria"])
        self.latent_dim = int(config["embedding_size"])
        self.n_layers = int(config["n_layers"])
        self.ca_weight = float(config["ca_weight"])
        self.rd_weight = float(config["rd_weight"])
        self.rd_topk = int(config["rd_topk"])
        self.rating_max = float(config["rating_max"])
        self.high_rating_threshold = float(config["high_rating_threshold"])

        user_sem, user_sem_ids = self._load_semantic_embeddings(
            embeddings_path=config["user_embeddings_path"],
            ids_path=config["user_embedding_ids_path"],
            criteria_path=config["user_embedding_criteria_path"],
            dataset=dataset,
            field=self.USER_ID,
            n_entities=self.n_users,
            entity_name="user",
        )
        item_sem, item_sem_ids = self._load_semantic_embeddings(
            embeddings_path=config["item_embeddings_path"],
            ids_path=config["item_embedding_ids_path"],
            criteria_path=config["item_embedding_criteria_path"],
            dataset=dataset,
            field=self.ITEM_ID,
            n_entities=self.n_items,
            entity_name="item",
        )
        if user_sem.size(-1) != item_sem.size(-1):
            raise ValueError(
                "User and item semantic embeddings must have the same embedding dimension."
            )

        self.register_buffer("pretrain_user_embeddings", user_sem, persistent=False)
        self.register_buffer("pretrain_item_embeddings", item_sem, persistent=False)
        self.register_buffer("semantic_user_ids", user_sem_ids, persistent=False)
        self.register_buffer("semantic_item_ids", item_sem_ids, persistent=False)

        self._build_model(user_sem.size(-1))
        ui_adj, ic_adj, cc_adj = self._construct_relation_graphs(dataset)
        self.register_buffer("ui_norm_adj", ui_adj, persistent=False)
        self.register_buffer("ic_norm_adj", ic_adj, persistent=False)
        self.register_buffer("cc_norm_adj", cc_adj, persistent=False)
        self._init_weights()

        semantic_neighbors = self._precompute_semantic_neighbors()
        self.register_buffer("semantic_neighbors", semantic_neighbors, persistent=False)

    def _load_semantic_embeddings(
        self,
        embeddings_path,
        ids_path,
        criteria_path,
        dataset,
        field,
        n_entities,
        entity_name,
    ):
        embeddings_path = Path(embeddings_path)
        ids_path = Path(ids_path)
        criteria_path = Path(criteria_path)
        if embeddings_path.suffix != ".npy":
            raise ValueError(f"{entity_name} semantic embeddings must be stored as a .npy file.")
        if not embeddings_path.exists():
            raise FileNotFoundError(f"Semantic embedding file not found: {embeddings_path}")
        if not ids_path.exists():
            raise FileNotFoundError(f"Semantic ID file not found: {ids_path}")
        if not criteria_path.exists():
            raise FileNotFoundError(f"Semantic criteria file not found: {criteria_path}")

        raw_embeddings = np.load(embeddings_path)
        entity_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        criteria = json.loads(criteria_path.read_text(encoding="utf-8"))

        if not isinstance(entity_ids, list) or not all(isinstance(x, str) for x in entity_ids):
            raise ValueError(f"{ids_path} must contain a JSON list of string entity IDs.")
        if criteria != self.criteria:
            raise ValueError(
                f"Criterion order mismatch in {criteria_path}: expected {self.criteria}, got {criteria}."
            )
        if raw_embeddings.ndim != 3:
            raise ValueError(
                f"{entity_name} semantic embeddings must have shape [entities, criteria, dim], "
                f"got {raw_embeddings.shape}."
            )
        if raw_embeddings.shape[0] != len(entity_ids):
            raise ValueError(
                f"{entity_name} embedding count does not match the number of entity IDs."
            )
        if raw_embeddings.shape[1] != self.n_cri:
            raise ValueError(
                f"{entity_name} semantic embeddings must contain {self.n_cri} criteria, "
                f"got {raw_embeddings.shape[1]}."
            )
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError(f"Duplicate {entity_name} IDs were found in {ids_path}.")

        token_to_internal = dataset.field2token_id[field]
        aligned = torch.zeros(
            (n_entities, self.n_cri, raw_embeddings.shape[2]), dtype=torch.float32
        )
        assigned = torch.zeros(n_entities, dtype=torch.bool)
        internal_ids = []

        for source_index, entity_id in enumerate(entity_ids):
            if entity_id not in token_to_internal:
                raise ValueError(
                    f"{entity_name} ID '{entity_id}' from semantic embeddings is absent from the RecBole dataset."
                )
            internal_id = int(token_to_internal[entity_id])
            if assigned[internal_id]:
                raise ValueError(
                    f"Multiple semantic embeddings map to internal {entity_name} ID {internal_id}."
                )
            aligned[internal_id] = torch.from_numpy(raw_embeddings[source_index]).float()
            assigned[internal_id] = True
            internal_ids.append(internal_id)

        required_internal_ids = sorted(
            int(internal_id)
            for internal_id in token_to_internal.values()
            if int(internal_id) != 0
        )
        missing = [internal_id for internal_id in required_internal_ids if not bool(assigned[internal_id])]
        if missing:
            missing_tokens = [str(dataset.field2id_token[field][internal_id]) for internal_id in missing]
            preview = missing_tokens[:20]
            raise ValueError(
                f"Missing criterion-specific {entity_name} semantic embeddings for {len(missing)} "
                f"dataset entities. First missing IDs: {preview}. "
                "No semantic fallback is applied; every non-padding entity must have a "
                "training-derived profile for every criterion."
            )

        unexpected_internal_ids = sorted(set(internal_ids) - set(required_internal_ids))
        if unexpected_internal_ids:
            unexpected_tokens = [
                str(dataset.field2id_token[field][internal_id])
                for internal_id in unexpected_internal_ids
            ]
            raise ValueError(
                f"Unexpected {entity_name} semantic embeddings for non-required IDs: "
                f"{unexpected_tokens[:20]}"
            )

        return aligned, torch.tensor(required_internal_ids, dtype=torch.long)

    def _build_model(self, semantic_dim):
        self.user_embedding = nn.Embedding(self.n_users, self.latent_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.latent_dim)
        self.criterion_embedding = nn.Embedding(self.n_cri, self.latent_dim)

        adapter_hidden_dims = [2 * self.latent_dim]
        self.user_semantic_adapter = MLPProjector(
            semantic_dim, self.latent_dim, hidden_dims=adapter_hidden_dims
        )
        self.item_semantic_adapter = MLPProjector(
            semantic_dim, self.latent_dim, hidden_dims=adapter_hidden_dims
        )
        self.criterion_scorers = nn.ModuleList(
            [
                MLPProjector(
                    2 * self.latent_dim,
                    1,
                    hidden_dims=[self.latent_dim],
                )
                for _ in range(self.n_cri)
            ]
        )
        self.beta_c_logits = nn.Parameter(torch.zeros(self.n_cri))
        self.bpr_loss = BPRLoss()

    def _construct_relation_graphs(self, dataset):
        user_ids = dataset.inter_feat[self.USER_ID].cpu().numpy()
        item_ids = dataset.inter_feat[self.ITEM_ID].cpu().numpy()
        criterion_ratings = np.column_stack(
            [dataset.inter_feat[criterion].cpu().numpy() for criterion in self.criteria]
        )
        return build_relation_adjacencies(
            n_users=self.n_users,
            n_items=self.n_items,
            n_criteria=self.n_cri,
            user_ids=user_ids,
            item_ids=item_ids,
            criterion_ratings=criterion_ratings,
            rating_max=self.rating_max,
            high_rating_threshold=self.high_rating_threshold,
        )

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.criterion_embedding.weight)

    def _precompute_semantic_neighbors(self):
        if self.rd_weight == 0.0:
            return torch.empty((self.n_users, 0), dtype=torch.long)
        if self.semantic_user_ids.numel() <= self.rd_topk:
            raise ValueError(
                f"rd_topk={self.rd_topk} requires more than {self.rd_topk} users with semantic profiles."
            )

        user_ids = self.semantic_user_ids
        frozen_repr = F.normalize(
            self.pretrain_user_embeddings[user_ids].mean(dim=1),
            dim=-1,
        )
        similarity = frozen_repr @ frozen_repr.t()
        similarity.fill_diagonal_(-torch.inf)
        local_neighbors = torch.topk(similarity, k=self.rd_topk, dim=-1).indices
        global_neighbors = user_ids[local_neighbors]

        neighbor_table = torch.full(
            (self.n_users, self.rd_topk),
            fill_value=-1,
            dtype=torch.long,
        )
        neighbor_table[user_ids] = global_neighbors
        return neighbor_table

    def forward(self):
        all_embeddings = torch.cat(
            [
                self.user_embedding.weight,
                self.item_embedding.weight,
                self.criterion_embedding.weight,
            ],
            dim=0,
        )
        embeddings_list = [all_embeddings]

        for _ in range(self.n_layers):
            message = (
                torch.sparse.mm(self.ui_norm_adj, all_embeddings)
                + torch.sparse.mm(self.ic_norm_adj, all_embeddings)
                + torch.sparse.mm(self.cc_norm_adj, all_embeddings)
            )
            all_embeddings = F.elu(message)
            embeddings_list.append(all_embeddings)

        final_embeddings = torch.stack(embeddings_list, dim=1).mean(dim=1)
        return torch.split(
            final_embeddings,
            [self.n_users, self.n_items, self.n_cri],
        )

    def get_semantic_embeddings(self):
        user_sem = self.pretrain_user_embeddings
        item_sem = self.pretrain_item_embeddings
        if user_sem.ndim != 3 or item_sem.ndim != 3:
            raise ValueError("Semantic embeddings must be criterion-specific 3-D tensors.")
        if user_sem.size(1) != self.n_cri or item_sem.size(1) != self.n_cri:
            raise ValueError("Semantic embedding criterion dimension does not match the model.")

        user_sem_proj = self.user_semantic_adapter(
            user_sem.reshape(-1, user_sem.size(-1))
        ).view(self.n_users, self.n_cri, self.latent_dim)
        item_sem_proj = self.item_semantic_adapter(
            item_sem.reshape(-1, item_sem.size(-1))
        ).view(self.n_items, self.n_cri, self.latent_dim)
        return user_sem_proj, item_sem_proj

    def compute_criterion_scores(
        self,
        u_ids,
        i_ids,
        u_final,
        i_final,
        c_final,
        u_sem_all,
        i_sem_all,
    ):
        u_ids = u_ids.to(self.device)
        i_ids = i_ids.to(self.device)
        u_coll = u_final[u_ids]
        i_coll = i_final[i_ids]
        u_sem = u_sem_all[u_ids]
        i_sem = i_sem_all[i_ids]
        beta = torch.sigmoid(self.beta_c_logits)

        sem_scores = []
        coll_scores = []
        fused_scores = []
        for c in range(self.n_cri):
            r_sem = self.criterion_scorers[c](
                torch.cat([u_sem[:, c, :], i_sem[:, c, :]], dim=-1)
            ).squeeze(-1)
            e_c = c_final[c].unsqueeze(0)
            r_coll = torch.sum((u_coll * e_c) * (i_coll * e_c), dim=-1)
            r_hat = beta[c] * r_sem + (1.0 - beta[c]) * r_coll
            sem_scores.append(r_sem)
            coll_scores.append(r_coll)
            fused_scores.append(r_hat)

        return (
            torch.stack(sem_scores, dim=-1),
            torch.stack(coll_scores, dim=-1),
            torch.stack(fused_scores, dim=-1),
        )

    def compute_overall_score(
        self,
        u_ids,
        i_ids,
        u_final,
        i_final,
        c_final,
        u_sem_all,
        i_sem_all,
    ):
        _, _, fused = self.compute_criterion_scores(
            u_ids,
            i_ids,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )
        return fused.sum(dim=-1)

    def _compute_alignment_loss(self, c_final, u_sem_all, i_sem_all):
        if self.ca_weight == 0.0:
            return torch.zeros((), device=self.device)
        user_sem = u_sem_all[self.semantic_user_ids]
        item_sem = i_sem_all[self.semantic_item_ids]
        denominator = user_sem.size(0) + item_sem.size(0)
        if denominator == 0:
            raise ValueError("Criterion alignment requires semantic user and item profiles.")

        e_sem_c = (user_sem.sum(dim=0) + item_sem.sum(dim=0)) / denominator
        e_sem_c = F.normalize(e_sem_c, dim=-1)
        e_coll_c = F.normalize(c_final, dim=-1)
        return (1.0 - (e_sem_c * e_coll_c).sum(dim=-1)).sum()

    def _compute_retrieval_distillation_loss(
        self,
        users,
        items,
        u_final,
        i_final,
        c_final,
        u_sem_all,
        i_sem_all,
    ):
        if self.rd_weight == 0.0:
            return torch.zeros((), device=self.device)

        users = users.to(self.device)
        items = items.to(self.device)
        neighbors = self.semantic_neighbors[users]
        if torch.any(neighbors < 0):
            raise ValueError("Retrieval-based distillation received a user without semantic neighbors.")

        batch_size = users.size(0)
        neighbor_users = neighbors.reshape(-1)
        neighbor_items = items.unsqueeze(1).expand(-1, self.rd_topk).reshape(-1)

        with torch.no_grad():
            _, _, teacher_predictions = self.compute_criterion_scores(
                neighbor_users,
                neighbor_items,
                u_final,
                i_final,
                c_final,
                u_sem_all,
                i_sem_all,
            )
            teacher = teacher_predictions.view(
                batch_size, self.rd_topk, self.n_cri
            ).mean(dim=1)

        _, _, student = self.compute_criterion_scores(
            users,
            items,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )
        return F.mse_loss(student, teacher)

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]

        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()

        y_pos = self.compute_overall_score(
            user,
            pos_item,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )
        y_neg = self.compute_overall_score(
            user,
            neg_item,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )
        bpr_loss = self.bpr_loss(y_pos, y_neg)
        ca_loss = self._compute_alignment_loss(c_final, u_sem_all, i_sem_all)
        rd_loss = self._compute_retrieval_distillation_loss(
            user,
            pos_item,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )
        return bpr_loss + self.ca_weight * ca_loss + self.rd_weight * rd_loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()
        return self.compute_overall_score(
            user,
            item,
            u_final,
            i_final,
            c_final,
            u_sem_all,
            i_sem_all,
        )

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID].to(self.device)
        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()
        all_items = torch.arange(self.n_items, device=self.device)

        scores = []
        for u in user:
            u_ids = u.expand(self.n_items)
            score = self.compute_overall_score(
                u_ids,
                all_items,
                u_final,
                i_final,
                c_final,
                u_sem_all,
                i_sem_all,
            )
            scores.append(score.unsqueeze(0))
        return torch.cat(scores, dim=0)
