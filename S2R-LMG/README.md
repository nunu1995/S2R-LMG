# S2R-LMG Code Release

This package contains the S2R-LMG training code and a leakage-safe offline LLM profile generation pipeline.

## Important: train-only semantic generation

To avoid data leakage, user/item prompts and LLM profiles must be generated **only from training interactions**.
The preprocessing script exports a train-only raw file such as:

```text
processed_TA/unprocess_train_dataset/TA.tr.raw.txt
```

Use this file as the input to `embedding/s2r_lmg_profile_pipeline.py`. Do **not** pass the original full raw dataset to the LLM profile pipeline.

## API key

No API key is hard-coded. Set it as an environment variable:

```bash
export OPENAI_API_KEY="YOUR_KEY"
```

## Offline profile and embedding generation

Example for RB:

```bash
python embedding/s2r_lmg_profile_pipeline.py \
  --dataset RB \
  --train_file processed_RB/unprocess_train_dataset/RB.tr.raw.txt \
  --output_dir semantic_cache/RB \
  --entity both \
  --make_prompts \
  --generate_profiles \
  --generate_embeddings
```

The generated semantic embeddings are cached offline and used during model training. No online LLM inference is involved in iterative training.

## Leakage checks

- The LLM prompt pipeline reads only `*.tr.raw.txt` train-only files.
- Validation/test interactions are not used for prompt construction, profile generation, or semantic embedding generation.
- `data/preprocess_rating.py` explicitly requires a train-only rating file if profile labels are added.

## Notes

The main training code depends on RecBole and your processed dataset layout. Adjust `data_path`, semantic embedding paths, and RecBole dataset configuration as needed for your environment.
