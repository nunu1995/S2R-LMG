# S2R-LMG: Scoring-to-Ranking Language Model-Guided Graph Framework

This repository provides the implementation of **S2R-LMG**, a language model-guided graph framework for multi-criteria recommendation under a scoring-to-ranking formulation.

S2R-LMG combines two complementary views:

- a **collaborative view**, which constructs a user--item--criterion tripartite graph and performs criterion-aware message passing;
- a **semantic view**, which uses LLM-generated user/item profiles to obtain criterion-aware semantic representations.

The semantic and collaborative views are coupled through representation-level alignment and retrieval-based distillation.

---

## 1. Repository Structure

```text
S2R-LMG/
├── config.py
├── main.py
├── README.md
├── data/
│   ├── preprocess.py
│   ├── graph_utils.py
│   └── ...
├── model/
│   ├── s2r_lmg.py
│   ├── projector.py
│   └── ...
├── embedding/
│   ├── s2r_lmg_profile_pipeline.py
│   └── ...
├── unprocess_train_dataset/
│   ├── TA.tr.raw.txt
│   ├── YM.tr.raw.txt
│   └── RB.tr.raw.txt
└── semantic_cache/
    ├── TA/
    ├── YM/
    └── RB/
```

The key script for leakage-safe semantic profile generation is:

```text
embedding/s2r_lmg_profile_pipeline.py
```

This script integrates user/item prompt construction, LLM-based profile generation, and semantic embedding generation.

---

## 2. Environment

We recommend Python 3.8+.

Install dependencies:

```bash
pip install -r requirements.txt
```

Core packages include:

```bash
pip install numpy pandas scipy scikit-learn torch recbole openai tqdm
```

Optional packages for visualization:

```bash
pip install matplotlib seaborn
```

---

## 3. Data Preparation

### 3.1 Raw Multi-Criteria Data

Each dataset contains user--item interactions with an overall rating and multiple criterion ratings.

Supported datasets:

| Dataset | Criteria |
|---|---|
| TA | business, checkin, cleanliness, location, rooms, service, value |
| YM | story, acting, direction, visuals |
| RB | appearance, aroma, palate, taste |

The raw file should contain at least the following columns:

```text
UserID, ItemID, overall, <criterion_1>, ..., <criterion_C>
```

For example, the RB dataset should contain:

```text
UserID, ItemID, overall, appearance, aroma, palate, taste
```

### 3.2 Train/Validation/Test Split

The raw data should first be split into training, validation, and test sets.

The split ratio used in the paper is:

```text
train : validation : test = 70% : 10% : 20%
```

After splitting, export the training interactions into train-only raw files:

```text
unprocess_train_dataset/TA.tr.raw.txt
unprocess_train_dataset/YM.tr.raw.txt
unprocess_train_dataset/RB.tr.raw.txt
```

These train-only files are used for prompt construction and LLM profile generation.

---

## 4. Important Note on Data Leakage

To avoid information leakage, **LLM prompts must be constructed only from training interactions**.

The pipeline follows this order:

```text
Step 1: Split raw data into train/validation/test sets.
Step 2: Export train-only raw records as {TA,YM,RB}.tr.raw.txt.
Step 3: Generate user/item prompts from train-only records.
Step 4: Generate user/item profiles using the LLM.
Step 5: Encode generated profiles into semantic embeddings.
Step 6: Train S2R-LMG using training interactions.
Step 7: Evaluate the model on validation/test interactions.
```

No validation or test interactions are used for:

- prompt construction;
- user profile generation;
- item profile generation;
- semantic embedding generation.

This setting ensures that LLM-generated profiles do not contain information from the validation or test sets.

---

## 5. LLM Profile and Semantic Embedding Generation

### 5.1 API Key

Do not hard-code your API key in the code.

Set the OpenAI API key as an environment variable:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

### 5.2 Generate Prompts, Profiles, and Embeddings

For RB:

```bash
python embedding/s2r_lmg_profile_pipeline.py \
  --dataset RB \
  --train_file unprocess_train_dataset/RB.tr.raw.txt \
  --output_dir semantic_cache/RB \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings
```

For TA:

```bash
python embedding/s2r_lmg_profile_pipeline.py \
  --dataset TA \
  --train_file unprocess_train_dataset/TA.tr.raw.txt \
  --output_dir semantic_cache/TA \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings
```

For YM:

```bash
python embedding/s2r_lmg_profile_pipeline.py \
  --dataset YM \
  --train_file unprocess_train_dataset/YM.tr.raw.txt \
  --output_dir semantic_cache/YM \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings
```

### 5.3 Test on a Small Subset

To test the pipeline before processing all users/items:

```bash
python embedding/s2r_lmg_profile_pipeline.py \
  --dataset RB \
  --train_file unprocess_train_dataset/RB.tr.raw.txt \
  --output_dir semantic_cache/RB \
  --entity user \
  --make_prompts \
  --generate_profiles \
  --limit 5
```

### 5.4 Generated Files

For each dataset and entity type, the pipeline generates:

```text
semantic_cache/<DATASET>/user/user_prompts_<DATASET>.json
semantic_cache/<DATASET>/user/user_profiles_<DATASET>.json
semantic_cache/<DATASET>/user/user_profiles_np_<DATASET>.npy
semantic_cache/<DATASET>/user/user_profiles_np_<DATASET>_ids.json

semantic_cache/<DATASET>/item/item_prompts_<DATASET>.json
semantic_cache/<DATASET>/item/item_profiles_<DATASET>.json
semantic_cache/<DATASET>/item/item_profiles_np_<DATASET>.npy
semantic_cache/<DATASET>/item/item_profiles_np_<DATASET>_ids.json
```

The `*_ids.json` files store the user/item IDs corresponding to each embedding row.

---

## 6. Training S2R-LMG

After preparing collaborative data and semantic embeddings, run:

```bash
python main.py --dataset RB
```

or:

```bash
python main.py --dataset TA
python main.py --dataset YM
```

Depending on your local configuration, you may also specify paths explicitly:

```bash
python main.py \
  --dataset RB \
  --embedding_dir semantic_cache/RB \
  --device cuda
```

Please ensure that the semantic embedding paths in the configuration match the generated files.

---

## 7. Evaluation

The model is evaluated under the all-ranking protocol using:

```text
Precision@K
Recall@K
NDCG@K
```

The reported settings are:

```text
K = 5, 10
```

Example metrics:

```text
P@5, P@10, R@5, R@10, N@5, N@10
```

---

## 8. Main Hyperparameters

Typical hyperparameter settings:

```text
embedding dimension d: 128
number of GNN layers K: 2
batch size: 1024
optimizer: Adam
learning rate: searched from 1e-4 to 1e-1
lambda_CA: searched from {1, 0.5, 0.1, 0.05, 0.01}
lambda_RD: searched from {1, 0.5, 0.1, 0.05, 0.01}
```

The reported best settings include:

```text
K = 2
lambda_CA = 0.05
lambda_RD = 0.1
d = 128
```

---

## 9. Offline and Online Computation

S2R-LMG separates LLM-related preprocessing from iterative training.

Offline stage:

```text
LLM profile generation
semantic embedding generation
semantic-neighbor retrieval
```

Online training stage:

```text
graph propagation
semantic score computation
representation alignment
retrieval-based distillation
BPR optimization
```

No online LLM inference is involved during iterative training. The additional online cost only comes from lightweight operations over precomputed semantic embeddings.

---

## 10. Reproducibility Checklist

Before running experiments, please check:

- [ ] Raw data has been split into train/validation/test sets.
- [ ] `*.tr.raw.txt` contains training interactions only.
- [ ] No validation/test interactions are used in prompt construction.
- [ ] `OPENAI_API_KEY` is set as an environment variable.
- [ ] No API key is hard-coded in any script.
- [ ] Generated user/item embeddings align with user/item ID mappings.
- [ ] Semantic embedding paths in the config match generated files.
- [ ] The same train/validation/test split is used for all baselines.
- [ ] Early stopping and evaluation settings are consistent across models.

---

## 11. Notes for Reviewers

The uploaded code includes the previously missing scripts for train-only prompt construction, LLM-based profile generation, and semantic embedding generation.

These scripts clarify that LLM-generated profiles are built from training interactions only. The validation and test sets are never used for semantic profile construction or embedding generation.

---

## 12. Citation

```bibtex
@inproceedings{s2rlmg,
  title     = {Scoring-to-Ranking: A Language Model-Guided Graph Framework for Multi-Criteria Rating},
  author    = {Anonymous},
  booktitle = {Anonymous Submission},
  year      = {2026}
}
```
