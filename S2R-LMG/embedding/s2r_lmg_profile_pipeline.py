#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train-only LLM profile generation pipeline for S2R-LMG.

This file replaces the separated user/item prompt/profile/embedding scripts with
one reproducible and leakage-safe pipeline.

Main guarantees:
1. Prompts are built ONLY from the train-only raw file, e.g., RB.tr.raw.txt.
2. No OpenAI API key is hard-coded. Set OPENAI_API_KEY in the environment.
3. User and item profiles are generated separately but with the same logic.
4. Profile generation and embedding generation are offline preprocessing steps.
5. Generated files keep entity IDs so downstream training can align embeddings.

Example:
    export OPENAI_API_KEY="YOUR_KEY"

    python s2r_lmg_profile_pipeline.py \
        --dataset RB \
        --train_file unprocess_train_dataset/RB.tr.raw.txt \
        --output_dir semantic_cache/RB \
        --entity both \
        --make_prompts \
        --generate_profiles \
        --generate_embeddings

If profiles have already been generated, run only embeddings:
    python s2r_lmg_profile_pipeline.py \
        --dataset RB \
        --train_file unprocess_train_dataset/RB.tr.raw.txt \
        --output_dir semantic_cache/RB \
        --entity both \
        --generate_embeddings
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


EntityType = Literal["user", "item"]


DATASET_COLUMNS: Dict[str, Dict[str, Sequence[str]]] = {
    "TA": {
        "id_cols": ["UserID", "ItemID"],
        "overall_col": "overall",
        "criteria": [
            "business",
            "checkin",
            "cleanliness",
            "location",
            "rooms",
            "service",
            "value",
        ],
    },
    "YM": {
        "id_cols": ["UserID", "ItemID"],
        "overall_col": "overall",
        "criteria": [
            "story",
            "acting",
            "direction",
            "visuals",
        ],
    },
    "RB": {
        "id_cols": ["UserID", "ItemID"],
        "overall_col": "overall",
        "criteria": [
            "appearance",
            "aroma",
            "palate",
            "taste",
        ],
    },
}


@dataclass
class PromptRecord:
    entity_id: str
    prompt: List[Dict[str, str]]


def read_train_only_file(train_file: Path) -> pd.DataFrame:
    """Read the train-only raw interaction file.

    IMPORTANT:
        `train_file` must be created AFTER train/validation/test splitting.
        It must contain training interactions only. Do not pass a full raw file.
    """
    if not train_file.exists():
        raise FileNotFoundError(f"Train-only file not found: {train_file}")

    # Try normal CSV first. Fall back to tab-separated if needed.
    try:
        df = pd.read_csv(train_file)
        if df.shape[1] == 1:
            df = pd.read_csv(train_file, sep="\t")
    except Exception:
        df = pd.read_csv(train_file, sep="\t")

    return df


def validate_columns(df: pd.DataFrame, dataset: str) -> Tuple[str, List[str]]:
    if dataset not in DATASET_COLUMNS:
        raise ValueError(f"Unknown dataset {dataset}. Choose from {list(DATASET_COLUMNS)}.")

    cfg = DATASET_COLUMNS[dataset]
    required_cols = list(cfg["id_cols"]) + [cfg["overall_col"]] + list(cfg["criteria"])
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns for {dataset}: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    return cfg["overall_col"], list(cfg["criteria"])


def row_to_rating_dict(row: pd.Series, overall_col: str, criteria: Sequence[str]) -> Dict[str, str]:
    record = {
        "UserID": str(row["UserID"]),
        "ItemID": str(row["ItemID"]),
        "overall": str(row[overall_col]),
    }
    for c in criteria:
        record[c] = str(row[c])
    return record


def build_entity_prompts(
    df: pd.DataFrame,
    dataset: str,
    entity: EntityType,
    max_records_per_entity: Optional[int] = None,
) -> List[PromptRecord]:
    """Build grouped user/item prompts from training interactions only."""
    overall_col, criteria = validate_columns(df, dataset)

    group_col = "UserID" if entity == "user" else "ItemID"
    sort_col = "ItemID" if entity == "user" else "UserID"

    prompts: List[PromptRecord] = []
    grouped = df.sort_values([group_col, sort_col]).groupby(group_col, sort=True)

    for entity_id, group in grouped:
        if max_records_per_entity is not None and len(group) > max_records_per_entity:
            # Deterministic truncation after sorting keeps the pipeline reproducible.
            group = group.head(max_records_per_entity)

        records = [
            row_to_rating_dict(row, overall_col, criteria)
            for _, row in group.iterrows()
        ]
        prompts.append(PromptRecord(entity_id=str(entity_id), prompt=records))

    return prompts


def default_system_prompt(dataset: str, entity: EntityType) -> str:
    criteria = ", ".join(DATASET_COLUMNS[dataset]["criteria"])

    if entity == "user":
        target = "user"
        task = (
            "summarize the user's criterion-level preference tendencies, including "
            "favored and less favored criteria"
        )
        id_key = "UserID"
    else:
        target = "item"
        task = (
            "summarize the item's criterion-level characteristics, including "
            "strengths and weaknesses across criteria"
        )
        id_key = "ItemID"

    return (
        f"You are a multi-criteria recommendation assistant. "
        f"You will receive training-only multi-criteria rating records for one {target}. "
        f"The criteria are: {criteria}. "
        f"Your task is to {task}. "
        f"Return only a valid JSON object with two fields: "
        f"\"{id_key}\" and \"summarization\". "
        f"The summarization should be concise, criterion-wise, and should not mention "
        f"validation or test information."
    )


def load_system_prompt(system_prompt_file: Optional[Path], dataset: str, entity: EntityType) -> str:
    if system_prompt_file is not None:
        if not system_prompt_file.exists():
            raise FileNotFoundError(f"System prompt file not found: {system_prompt_file}")
        return system_prompt_file.read_text(encoding="utf-8")
    return default_system_prompt(dataset, entity)


def save_prompts(prompts: List[PromptRecord], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"entity_id": p.entity_id, "prompt": p.prompt} for p in prompts]
    out_file.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def load_prompts(prompt_file: Path) -> List[PromptRecord]:
    data = json.loads(prompt_file.read_text(encoding="utf-8"))
    prompts = []
    for item in data:
        # Backward compatibility with old files that only had {"prompt": [...]}.
        entity_id = item.get("entity_id")
        prompt = item["prompt"]
        if entity_id is None and len(prompt) > 0:
            entity_id = prompt[0].get("UserID") or prompt[0].get("ItemID")
        prompts.append(PromptRecord(entity_id=str(entity_id), prompt=prompt))
    return prompts


def try_count_tokens(text: str, model: str) -> int:
    """Count tokens with tiktoken if available; otherwise approximate."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Conservative approximation: about 4 chars per token for English/JSON.
        return max(1, len(text) // 4)


def truncate_records_by_token_budget(
    records: List[Dict[str, str]],
    system_prompt: str,
    model: str,
    max_input_tokens: int,
) -> List[Dict[str, str]]:
    """Truncate record list so system + user JSON stays within token budget."""
    kept: List[Dict[str, str]] = []
    system_tokens = try_count_tokens(system_prompt, model)
    budget = max_input_tokens - system_tokens
    if budget <= 0:
        raise ValueError("System prompt exceeds max_input_tokens.")

    total = 0
    for r in records:
        r_text = json.dumps(r, ensure_ascii=False, separators=(",", ":"))
        r_tokens = try_count_tokens(r_text, model)
        if total + r_tokens > budget:
            break
        kept.append(r)
        total += r_tokens

    # Ensure at least one record if original records are not empty.
    if not kept and records:
        kept.append(records[0])
    return kept


def get_openai_client():
    """Create OpenAI client without hard-coding credentials."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Do not hard-code API keys in the code. "
            "Set it in the environment before running profile/embedding generation."
        )
    try:
        from openai import OpenAI  # type: ignore

        return OpenAI(api_key=api_key)
    except Exception as e:
        raise ImportError(
            "Failed to import OpenAI client. Install with: pip install openai"
        ) from e


def extract_json_object(text: str) -> Dict[str, str]:
    """Parse JSON returned by the model; fall back to extracting the outer object."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Cannot parse response as JSON: {text[:500]}")


def call_chat_profile(
    client,
    prompt_records: List[Dict[str, str]],
    system_prompt: str,
    entity: EntityType,
    entity_id: str,
    chat_model: str,
    max_input_tokens: int,
    max_retries: int,
    sleep_seconds: float,
) -> Dict[str, str]:
    truncated = truncate_records_by_token_budget(
        prompt_records, system_prompt, chat_model, max_input_tokens
    )
    user_content = json.dumps(truncated, ensure_ascii=False, separators=(",", ":"))

    id_key = "UserID" if entity == "user" else "ItemID"

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=chat_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            )
            text = completion.choices[0].message.content or ""
            obj = extract_json_object(text)

            summarization = str(obj.get("summarization", "")).strip()
            returned_id = str(obj.get(id_key, entity_id)).strip()

            if not summarization:
                # Keep an explicit fallback instead of silently dropping the entity.
                summarization = text.strip()

            return {id_key: returned_id, "summarization": summarization}

        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = sleep_seconds * (attempt + 1)
            print(f"[WARN] Chat call failed for {entity} {entity_id}: {e}. Retrying in {wait:.1f}s.")
            time.sleep(wait)

    raise RuntimeError("Unreachable retry state.")


def generate_profiles(
    prompts: List[PromptRecord],
    dataset: str,
    entity: EntityType,
    out_file: Path,
    system_prompt_file: Optional[Path],
    chat_model: str,
    max_input_tokens: int,
    max_retries: int,
    sleep_seconds: float,
    start: int = 0,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    client = get_openai_client()
    system_prompt = load_system_prompt(system_prompt_file, dataset, entity)

    selected = prompts[start : None if limit is None else start + limit]
    profiles: List[Dict[str, str]] = []

    for idx, p in enumerate(selected, start=start):
        print(f"[INFO] Generating {entity} profile {idx + 1}/{len(prompts)}; id={p.entity_id}")
        profile = call_chat_profile(
            client=client,
            prompt_records=p.prompt,
            system_prompt=system_prompt,
            entity=entity,
            entity_id=p.entity_id,
            chat_model=chat_model,
            max_input_tokens=max_input_tokens,
            max_retries=max_retries,
            sleep_seconds=sleep_seconds,
        )
        profiles.append(profile)

        # Incremental save for crash recovery.
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(profiles, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    # Save pickle copy for backward compatibility.
    with out_file.with_suffix(".pkl").open("wb") as f:
        pickle.dump(profiles, f)

    return profiles


def load_profiles(profile_file: Path) -> List[Dict[str, str]]:
    if not profile_file.exists():
        raise FileNotFoundError(f"Profile file not found: {profile_file}")
    return json.loads(profile_file.read_text(encoding="utf-8"))


def call_embedding(
    client,
    text: str,
    embedding_model: str,
    max_retries: int,
    sleep_seconds: float,
) -> np.ndarray:
    for attempt in range(max_retries):
        try:
            response = client.embeddings.create(model=embedding_model, input=text)
            return np.asarray(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = sleep_seconds * (attempt + 1)
            print(f"[WARN] Embedding call failed: {e}. Retrying in {wait:.1f}s.")
            time.sleep(wait)
    raise RuntimeError("Unreachable retry state.")


def generate_embeddings(
    profiles: List[Dict[str, str]],
    entity: EntityType,
    out_prefix: Path,
    embedding_model: str,
    max_retries: int,
    sleep_seconds: float,
) -> np.ndarray:
    client = get_openai_client()
    id_key = "UserID" if entity == "user" else "ItemID"

    ids: List[str] = []
    embeddings: List[np.ndarray] = []

    for idx, p in enumerate(profiles):
        entity_id = str(p.get(id_key, p.get("entity_id", idx)))
        text = str(p.get("summarization", "")).strip()
        if not text:
            text = "No profile summary is available."

        print(f"[INFO] Generating embedding for {entity} {idx + 1}/{len(profiles)}; id={entity_id}")
        emb = call_embedding(
            client=client,
            text=text,
            embedding_model=embedding_model,
            max_retries=max_retries,
            sleep_seconds=sleep_seconds,
        )
        ids.append(entity_id)
        embeddings.append(emb)

    arr = np.vstack(embeddings).astype(np.float32) if embeddings else np.empty((0, 0), dtype=np.float32)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_prefix) + ".npy", arr)
    with (out_prefix.with_name(out_prefix.name + "_ids.json")).open("w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False, separators=(",", ":"))
    with (out_prefix.with_suffix(".pkl")).open("wb") as f:
        pickle.dump(embeddings, f)

    return arr


def pipeline_for_entity(args: argparse.Namespace, entity: EntityType) -> None:
    dataset = args.dataset.upper()
    out_dir = Path(args.output_dir) / entity
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_file = out_dir / f"{entity}_prompts_{dataset}.json"
    profile_file = out_dir / f"{entity}_profiles_{dataset}.json"
    embedding_prefix = out_dir / f"{entity}_profiles_np_{dataset}"

    if args.make_prompts:
        df = read_train_only_file(Path(args.train_file))
        prompts = build_entity_prompts(
            df=df,
            dataset=dataset,
            entity=entity,
            max_records_per_entity=args.max_records_per_entity,
        )
        save_prompts(prompts, prompt_file)
        print(f"[OK] Saved {len(prompts)} {entity} prompts to {prompt_file}")
    else:
        prompts = load_prompts(prompt_file) if prompt_file.exists() else []

    if args.generate_profiles:
        if not prompts:
            prompts = load_prompts(prompt_file)
        system_prompt_file = None
        if entity == "user" and args.user_system_prompt:
            system_prompt_file = Path(args.user_system_prompt)
        if entity == "item" and args.item_system_prompt:
            system_prompt_file = Path(args.item_system_prompt)

        profiles = generate_profiles(
            prompts=prompts,
            dataset=dataset,
            entity=entity,
            out_file=profile_file,
            system_prompt_file=system_prompt_file,
            chat_model=args.chat_model,
            max_input_tokens=args.max_input_tokens,
            max_retries=args.max_retries,
            sleep_seconds=args.sleep_seconds,
            start=args.start,
            limit=args.limit,
        )
        print(f"[OK] Saved {len(profiles)} {entity} profiles to {profile_file}")

    if args.generate_embeddings:
        profiles = load_profiles(profile_file)
        arr = generate_embeddings(
            profiles=profiles,
            entity=entity,
            out_prefix=embedding_prefix,
            embedding_model=args.embedding_model,
            max_retries=args.max_retries,
            sleep_seconds=args.sleep_seconds,
        )
        print(f"[OK] Saved {entity} embeddings to {embedding_prefix}.npy; shape={arr.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-safe train-only LLM profile pipeline for S2R-LMG."
    )
    parser.add_argument("--dataset", required=True, choices=["TA", "YM", "RB", "ta", "ym", "rb"])
    parser.add_argument(
        "--train_file",
        required=True,
        help="Train-only raw file, e.g., unprocess_train_dataset/RB.tr.raw.txt. "
        "Do NOT pass a full unsplit raw data file.",
    )
    parser.add_argument("--output_dir", default="semantic_cache")
    parser.add_argument("--entity", choices=["user", "item", "both"], default="both")

    parser.add_argument("--make_prompts", action="store_true")
    parser.add_argument("--generate_profiles", action="store_true")
    parser.add_argument("--generate_embeddings", action="store_true")

    parser.add_argument("--user_system_prompt", default=None)
    parser.add_argument("--item_system_prompt", default=None)

    parser.add_argument("--chat_model", default="gpt-3.5-turbo")
    parser.add_argument("--embedding_model", default="text-embedding-ada-002")
    parser.add_argument("--max_input_tokens", type=int, default=12000)
    parser.add_argument("--max_records_per_entity", type=int, default=None)

    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=2.0)

    # Useful for testing profile generation on a small subset.
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    if not (args.make_prompts or args.generate_profiles or args.generate_embeddings):
        raise ValueError(
            "No action specified. Use one or more of: "
            "--make_prompts, --generate_profiles, --generate_embeddings."
        )

    return args


def main() -> None:
    args = parse_args()

    print("[INFO] Leakage-safe profile pipeline.")
    print("[INFO] The train_file must contain TRAINING interactions only.")
    print(f"[INFO] Dataset={args.dataset.upper()} | Entity={args.entity}")
    print(f"[INFO] Train file={args.train_file}")
    print(f"[INFO] Output dir={args.output_dir}")

    entities: Iterable[EntityType]
    if args.entity == "both":
        entities = ["user", "item"]
    else:
        entities = [args.entity]  # type: ignore[list-item]

    for entity in entities:
        pipeline_for_entity(args, entity)


if __name__ == "__main__":
    main()
