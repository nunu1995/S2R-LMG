import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.loss import BPRLoss
from recbole.utils import InputType
from utils.graph_utils import normalize_adjacency_matrix
from model.projector import MLPProjector


class S2R_LMG(GeneralRecommender):
    """S2R-LMG: scoring-to-ranking language-model-guided graph recommender."""
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset, n_cri, co_matrix, user_item_criterion_ratings=None):
        super().__init__(config, dataset)
        self._init_model_params(config, dataset, n_cri, co_matrix, user_item_criterion_ratings)
        self._build_model()
        self.norm_adj_matrix = self._construct_graph().to(self.device)
        self._init_weights()

    def _init_model_params(self, config, dataset, n_cri, co_matrix, user_item_criterion_ratings):
        self.n_cri = int(n_cri)
        self.co_matrix = co_matrix
        self.latent_dim = int(config.embedding_size)
        self.n_layers = int(config.n_layers)
        self.reg_weight = float(config.reg_weight)
        self.ca_weight = float(getattr(config, "ca_weight", 0.0))
        self.rd_weight = float(getattr(config, "rd_weight", 0.0))
        self.rd_topk = int(getattr(config, "rd_topk", 10))
        self.user_item_criterion_ratings = user_item_criterion_ratings
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
        self.pretrain_user_embeddings, self.pretrain_item_embeddings = self._load_pretrained_embeddings(config)

    def _load_pretrained_embeddings(self, config):
        def load(path):
            if str(path).endswith('.npy'):
                return torch.from_numpy(np.load(path)).float()
            return torch.load(path, map_location='cpu').float()
        return load(config.user_embeddings_path), load(config.item_embeddings_path)

    def _build_model(self):
        self.user_embedding = nn.Embedding(self.n_users, self.latent_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.latent_dim)
        self.criterion_embedding = nn.Embedding(self.n_cri, self.latent_dim)
        d_sem = self.pretrain_user_embeddings.size(1) if self.pretrain_user_embeddings.dim() == 2 else self.pretrain_user_embeddings.size(-1)
        self.user_semantic_adapter = MLPProjector(d_sem, self.latent_dim)
        self.item_semantic_adapter = MLPProjector(d_sem, self.latent_dim)
        self.criterion_scorers = nn.ModuleList([
            MLPProjector(2 * self.latent_dim, 1, hidden_dims=[self.latent_dim])
            for _ in range(self.n_cri)
        ])
        self.alpha_c_logits = nn.Parameter(torch.zeros(self.n_cri))
        self.bpr_loss = BPRLoss()

    def _construct_graph(self):
        return normalize_adjacency_matrix(self.n_users, self.n_items, self.n_cri, self.interaction_matrix, self.co_matrix)

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.criterion_embedding.weight)

    def forward(self):
        all_embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight, self.criterion_embedding.weight], dim=0)
        embeddings_list = [all_embeddings]
        for _ in range(self.n_layers):
            all_embeddings = torch.sparse.mm(self.norm_adj_matrix, all_embeddings)
            embeddings_list.append(all_embeddings)
        final_embeddings = torch.stack(embeddings_list, dim=1).mean(dim=1)
        return torch.split(final_embeddings, [self.n_users, self.n_items, self.n_cri])

    def get_semantic_embeddings(self):
        user_sem = self.pretrain_user_embeddings.to(self.device)
        item_sem = self.pretrain_item_embeddings.to(self.device)
        if user_sem.dim() == 2:
            user_sem = user_sem.unsqueeze(1).repeat(1, self.n_cri, 1)
        if item_sem.dim() == 2:
            item_sem = item_sem.unsqueeze(1).repeat(1, self.n_cri, 1)
        U, C, d_sem = user_sem.size()
        I, C2, d_sem2 = item_sem.size()
        if C != self.n_cri or C2 != self.n_cri:
            raise ValueError(f"Semantic embeddings must have {self.n_cri} criteria, got {C} and {C2}.")
        user_sem_proj = self.user_semantic_adapter(user_sem.reshape(-1, d_sem)).view(U, C, self.latent_dim)
        item_sem_proj = self.item_semantic_adapter(item_sem.reshape(-1, d_sem2)).view(I, C, self.latent_dim)
        return user_sem_proj, item_sem_proj

    def compute_criterion_scores(self, u_ids, i_ids, u_final, i_final, c_final, u_sem_all, i_sem_all):
        u_ids = u_ids.to(self.device)
        i_ids = i_ids.to(self.device)
        u_coll, i_coll = u_final[u_ids], i_final[i_ids]
        u_sem, i_sem = u_sem_all[u_ids], i_sem_all[i_ids]
        alpha = torch.sigmoid(self.alpha_c_logits)
        sem_scores, coll_scores, fused_scores = [], [], []
        for c in range(self.n_cri):
            r_sem = self.criterion_scorers[c](torch.cat([u_sem[:, c, :], i_sem[:, c, :]], dim=-1)).squeeze(-1)
            e_c = c_final[c].unsqueeze(0)
            r_coll = torch.sum((u_coll * e_c) * (i_coll * e_c), dim=-1)
            r_hat = alpha[c] * r_sem + (1.0 - alpha[c]) * r_coll
            sem_scores.append(r_sem); coll_scores.append(r_coll); fused_scores.append(r_hat)
        return torch.stack(sem_scores, dim=-1), torch.stack(coll_scores, dim=-1), torch.stack(fused_scores, dim=-1)

    def compute_overall_score(self, u_ids, i_ids, u_final, i_final, c_final, u_sem_all, i_sem_all):
        _, _, fused = self.compute_criterion_scores(u_ids, i_ids, u_final, i_final, c_final, u_sem_all, i_sem_all)
        return fused.sum(dim=-1)

    def _compute_alignment_loss(self, c_final, u_sem_all, i_sem_all):
        e_sem_c = (u_sem_all.mean(dim=0) + i_sem_all.mean(dim=0)) / 2.0
        e_coll_c = c_final
        e_sem_c = F.normalize(e_sem_c, dim=-1)
        e_coll_c = F.normalize(e_coll_c, dim=-1)
        return (1.0 - (e_sem_c * e_coll_c).sum(dim=-1)).sum()

    def _semantic_user_neighbors(self, u_sem_all, users):
        user_repr = F.normalize(u_sem_all.mean(dim=1), dim=-1)  # [U, d]
        q = user_repr[users]
        sim = torch.matmul(q, user_repr.t())
        sim[:, users] = -1e9  # avoid self as teacher when possible
        k = min(self.rd_topk, max(1, self.n_users - 1))
        return torch.topk(sim, k=k, dim=-1).indices

    def _compute_retrieval_distillation_loss(self, users, items, u_final, i_final, c_final, u_sem_all, i_sem_all):
        if self.rd_weight <= 0:
            return torch.tensor(0.0, device=self.device)
        users = users.to(self.device)
        items = items.to(self.device)
        neigh = self._semantic_user_neighbors(u_sem_all, users)  # [B, K]
        with torch.no_grad():
            teacher_scores = []
            for b in range(users.size(0)):
                n_users = neigh[b]
                n_items = items[b].expand_as(n_users)
                t = self.compute_overall_score(n_users, n_items, u_final, i_final, c_final, u_sem_all, i_sem_all)
                teacher_scores.append(t.mean())
            teacher = torch.stack(teacher_scores, dim=0)
        student = self.compute_overall_score(users, items, u_final, i_final, c_final, u_sem_all, i_sem_all)
        return F.mse_loss(student, teacher)

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]
        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()
        y_pos = self.compute_overall_score(user, pos_item, u_final, i_final, c_final, u_sem_all, i_sem_all)
        y_neg = self.compute_overall_score(user, neg_item, u_final, i_final, c_final, u_sem_all, i_sem_all)
        bpr_loss = self.bpr_loss(y_pos, y_neg)
        reg_loss = (u_final[user].norm(2).pow(2) + i_final[pos_item].norm(2).pow(2) + i_final[neg_item].norm(2).pow(2)) * self.reg_weight
        ca_loss = self._compute_alignment_loss(c_final, u_sem_all, i_sem_all)
        rd_loss = self._compute_retrieval_distillation_loss(user, pos_item, u_final, i_final, c_final, u_sem_all, i_sem_all)
        return bpr_loss + reg_loss + self.ca_weight * ca_loss + self.rd_weight * rd_loss

    def predict(self, interaction):
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]
        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()
        return self.compute_overall_score(user, item, u_final, i_final, c_final, u_sem_all, i_sem_all)

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID].to(self.device)
        u_final, i_final, c_final = self.forward()
        u_sem_all, i_sem_all = self.get_semantic_embeddings()
        all_items = torch.arange(self.n_items, device=self.device)
        scores = []
        for u in user:
            u_ids = u.expand(self.n_items)
            scores.append(self.compute_overall_score(u_ids, all_items, u_final, i_final, c_final, u_sem_all, i_sem_all).unsqueeze(0))
        return torch.cat(scores, dim=0)
