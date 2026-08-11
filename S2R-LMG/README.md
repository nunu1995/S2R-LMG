# S2R-LMG

This repository contains the implementation of **S2R-LMG: Scoring-to-Ranking: A Language Model-Guided Graph Framework for Multi-Criteria Preference Ranking**.

S2R-LMG combines two complementary views for multi-criteria recommendation:

- a **collaborative view**, which constructs a user--item--criterion tripartite graph and performs relation-specific graph propagation; and
- a **semantic view**, which generates criterion-specific user/item profiles from training interactions, encodes them with a frozen LLM embedding model, and projects them through lightweight adapters.

The two views are integrated through criterion-level score fusion, representation-level alignment, and retrieval-based distillation.

## Repository Structure

```text
.
├── config.py
├── main.py
├── README.md
├── data/
│   └── preprocess.py
├── embedding/
│   ├── generate_profile.py
│   └── s2r_lmg_profile_pipeline.py
├── model/
│   ├── projector.py
│   └── s2r_lmg.py
├── train/
│   └── trainer.py
├── utils/
│   ├── graph_utils.py
│   ├── logging_utils.py
│   └── seed_utils.py
├── unprocess_dataset/
│   └── multi_TA.csv
├── user_introduction_prompts_TA.txt
└── item_introduction_prompts_TA.txt
```

## Dependencies

The code requires Python and the following packages:

```text
numpy
pandas
scipy
torch
recbole
openai
```

Install the dependencies in an environment compatible with your CUDA/PyTorch setup.

## Supported Datasets

The current code defines the following criterion orders:

- **TA**: `business`, `checkin`, `cleanliness`, `location`, `rooms`, `service`, `value`
- **YM**: `story`, `acting`, `direction`, `visuals`
- **RB**: `appearance`, `aroma`, `taste`, `palate`

The raw input CSV must contain:

```text
UserID, ItemID, overall, <criterion columns>
```

For example, TA requires:

```text
UserID,ItemID,overall,business,checkin,cleanliness,location,rooms,service,value
```

Duplicate user--item interactions and missing values in required fields are rejected.

## 1. Data Preprocessing

The preprocessing procedure:

1. reads the raw multi-criteria CSV;
2. keeps users with at least five interactions;
3. remaps user and item IDs;
4. performs a per-user 70%/10%/20% train/validation/test split with random seed 42;
5. writes RecBole benchmark files; and
6. writes a train-only raw CSV used for semantic profile generation.

Example for TA:

```bash
python - <<'PY'
from config import DATASET_CRITERIA
from data.preprocess import preprocess_data

train_file = preprocess_data(
    input_file="unprocess_dataset/multi_TA.csv",
    output_dir="processed_data",
    criteria=DATASET_CRITERIA["TA"],
    dataset="TA",
)
print(train_file)
PY
```

The train-only file is written to:

```text
processed_data/unprocess_train_dataset/TA.tr.raw.txt
```

The RecBole benchmark files are written to:

```text
processed_data/TA/TA.train.inter
processed_data/TA/TA.valid.inter
processed_data/TA/TA.test.inter
```

## 2. Criterion-Specific Profile and Embedding Generation

Semantic profiles are generated **only from training interactions**.
For every user/item and every criterion, the pipeline creates one criterion-specific profile:

```text
(entity, target criterion, complete multi-criteria training history)
    -> criterion-specific textual profile
    -> frozen LLM embedding
```

Set the OpenAI API key before profile generation:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

Generate prompts, profiles, and embeddings for both users and items:

```bash
python embedding/generate_profile.py \
  --dataset TA \
  --train_file processed_data/unprocess_train_dataset/TA.tr.raw.txt \
  --output_dir semantic_cache \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings
```

The default models configured in the current code are:

```text
chat model:       gpt-3.5-turbo
embedding model:  text-embedding-ada-002
```

They can be changed explicitly with:

```bash
--chat_model <model_name>
--embedding_model <model_name>
```

For TA, custom system prompts can also be supplied explicitly:

```bash
python embedding/generate_profile.py \
  --dataset TA \
  --train_file processed_data/unprocess_train_dataset/TA.tr.raw.txt \
  --output_dir semantic_cache \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings \
  --user_system_prompt user_introduction_prompts_TA.txt \
  --item_system_prompt item_introduction_prompts_TA.txt
```

If no system-prompt file is given, the built-in criterion-specific prompt is used.

### Semantic Output Files

For each entity type, the pipeline writes:

```text
semantic_cache/<DATASET>/user/user_prompts_<DATASET>.json
semantic_cache/<DATASET>/user/user_profiles_<DATASET>.json
semantic_cache/<DATASET>/user/user_profiles_np_<DATASET>.npy
semantic_cache/<DATASET>/user/user_profiles_np_<DATASET>_ids.json
semantic_cache/<DATASET>/user/user_profiles_np_<DATASET>_criteria.json

semantic_cache/<DATASET>/item/item_prompts_<DATASET>.json
semantic_cache/<DATASET>/item/item_profiles_<DATASET>.json
semantic_cache/<DATASET>/item/item_profiles_np_<DATASET>.npy
semantic_cache/<DATASET>/item/item_profiles_np_<DATASET>_ids.json
semantic_cache/<DATASET>/item/item_profiles_np_<DATASET>_criteria.json
```

The `.npy` tensors have shape:

```text
[number_of_entities, number_of_criteria, LLM_embedding_dimension]
```

The criterion order stored in `*_criteria.json` must exactly match the dataset configuration.

## 3. Train and Evaluate S2R-LMG

After the semantic embeddings have been generated, run:

```bash
python main.py \
  --dataset TA \
  --input_file unprocess_dataset/multi_TA.csv \
  --output_folder processed_data \
  --semantic_dir semantic_cache/TA
```

Default model settings include:

```text
embedding_size = 128
n_layers = 2
ca_weight = 0.05
rd_weight = 0.1
rd_topk = 10
learning_rate = 1e-3
high_rating_threshold = 3.0
```

They can be changed from the command line, for example:

```bash
python main.py \
  --dataset TA \
  --input_file unprocess_dataset/multi_TA.csv \
  --output_folder processed_data \
  --semantic_dir semantic_cache/TA \
  --embedding_size 128 \
  --n_layers 2 \
  --ca_weight 0.05 \
  --rd_weight 0.1 \
  --rd_topk 10 \
  --learning_rate 0.001 \
  --high_rating_threshold 3.0
```

## Retrieval-Based Distillation

For each user, S2R-LMG averages the frozen criterion-specific semantic embeddings and retrieves the top-`rd_topk` users by cosine similarity, excluding the user itself.

The semantic neighbor set is precomputed when the model is initialized. During training, the neighbors' criterion-level fused predictions for the current item are mean-pooled to form the teacher signal. Teacher predictions are evaluated under `torch.no_grad()`, corresponding to the stop-gradient operation in the paper.

The default neighborhood size is:

```text
rd_topk = 10
```

This parameter can be varied directly for sensitivity experiments, for example:

```bash
--rd_topk 5
--rd_topk 10
--rd_topk 20
--rd_topk 30
--rd_topk 50
```

Run separate experiments for each value.

## Strict Input and Error Handling

This implementation intentionally uses strict validation and does not silently repair invalid inputs.

In particular:

- there is no `try/except` fallback that suppresses errors;
- missing profiles or embeddings are not replaced with zeros;
- incomplete criterion-specific profile grids are rejected;
- criterion-order mismatches are rejected;
- unknown semantic entity IDs are rejected; and
- every non-padding user/item used by the RecBole dataset must have a criterion-specific semantic embedding.

If an entity appears in the RecBole dataset but has no training-derived semantic profile, model initialization raises an error rather than constructing a fallback representation.

## Notes on Reproducibility

- Profiles are built from **training interactions only**.
- The data split uses random seed 42 in `data/preprocess.py`.
- The default RecBole seed is 42 with reproducibility enabled.
- The criterion-specific semantic embeddings are fixed inputs; only the semantic adapters and recommendation model are optimized during recommendation training.

## Current Scope

The repository contains the main S2R-LMG implementation described above. The fixed-template profile (`w/ TP`) ablation is not implemented in this code package.
