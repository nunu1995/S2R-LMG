from __future__ import annotations
import argparse
import json
import os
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
        "criteria": ["story", "acting", "direction", "visuals"],
    },
    "RB": {
        "id_cols": ["UserID", "ItemID"],
        "overall_col": "overall",
        "criteria": ["appearance", "aroma", "taste", "palate"],
    },
}


@dataclass(frozen=True)
class PromptRecord:
    entity_id: str
    criterion: str
    ratings: List[Dict[str, str]]


def read_train_only_file(train_file: Path) -> pd.DataFrame:
    if not train_file.exists():
        raise FileNotFoundError(f"Train-only file not found: {train_file}")
    return pd.read_csv(train_file)


def validate_columns(df: pd.DataFrame, dataset: str) -> Tuple[str, List[str]]:
    if dataset not in DATASET_COLUMNS:
        raise ValueError(f"Unknown dataset {dataset}. Choose from {list(DATASET_COLUMNS)}.")

    cfg = DATASET_COLUMNS[dataset]
    required_cols = list(cfg["id_cols"]) + [cfg["overall_col"]] + list(cfg["criteria"])
    missing = [column for column in required_cols if column not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns for {dataset}: {missing}. Available columns: {list(df.columns)}"
        )
    if df[required_cols].isnull().any().any():
        raise ValueError("Missing values are not supported in profile-generation fields.")

    return str(cfg["overall_col"]), list(cfg["criteria"])


def row_to_rating_dict(
    row: pd.Series,
    overall_col: str,
    criteria: Sequence[str],
) -> Dict[str, str]:
    record = {
        "UserID": str(row["UserID"]),
        "ItemID": str(row["ItemID"]),
        "overall": str(row[overall_col]),
    }
    for criterion in criteria:
        record[criterion] = str(row[criterion])
    return record


def build_entity_prompts(
    df: pd.DataFrame,
    dataset: str,
    entity: EntityType,
) -> List[PromptRecord]:
    overall_col, criteria = validate_columns(df, dataset)
    group_col = "UserID" if entity == "user" else "ItemID"
    sort_col = "ItemID" if entity == "user" else "UserID"

    prompts: List[PromptRecord] = []
    grouped = df.sort_values([group_col, sort_col]).groupby(group_col, sort=True)
    for entity_id, group in grouped:
        ratings = [
            row_to_rating_dict(row, overall_col, criteria)
            for _, row in group.iterrows()
        ]
        if not ratings:
            raise ValueError(f"Entity {entity_id} has no training interactions.")
        for criterion in criteria:
            prompts.append(
                PromptRecord(
                    entity_id=str(entity_id),
                    criterion=criterion,
                    ratings=ratings,
                )
            )
    return prompts


def default_system_prompt(dataset: str, entity: EntityType) -> str:
    criteria = ", ".join(DATASET_COLUMNS[dataset]["criteria"])
    if entity == "user":
        task = (
            "summarize the user's preference characteristics with respect to the target criterion"
        )
    else:
        task = (
            "summarize the item's characteristics with respect to the target criterion"
        )

    return (
        "You are a multi-criteria rating assistant. "
        f"The criteria are: {criteria}. "
        "You will receive training-only multi-criteria rating records for one entity and one "
        "target criterion. "
        f"Your task is to {task}. "
        "Use the complete multi-criteria history as evidence; the remaining criteria may be used "
        "as contextual evidence. "
        "Return only a valid JSON object with exactly one field named \"summarization\"."
    )


def load_system_prompt(
    system_prompt_file: Optional[Path],
    dataset: str,
    entity: EntityType,
) -> str:
    if system_prompt_file is None:
        return default_system_prompt(dataset, entity)
    if not system_prompt_file.exists():
        raise FileNotFoundError(f"System prompt file not found: {system_prompt_file}")
    text = system_prompt_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"System prompt file is empty: {system_prompt_file}")
    return text


def _prompt_payload(prompt: PromptRecord) -> Dict[str, object]:
    return {
        "target_criterion": prompt.criterion,
        "ratings": prompt.ratings,
    }


def save_prompts(prompts: List[PromptRecord], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "entity_id": prompt.entity_id,
            "criterion": prompt.criterion,
            "prompt": _prompt_payload(prompt),
        }
        for prompt in prompts
    ]
    out_file.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def load_prompts(prompt_file: Path) -> List[PromptRecord]:
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    data = json.loads(prompt_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Prompt file must contain a JSON list.")

    prompts: List[PromptRecord] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Every prompt record must be a JSON object.")
        if set(item) != {"entity_id", "criterion", "prompt"}:
            raise ValueError(
                "Every prompt record must contain exactly entity_id, criterion, and prompt."
            )
        payload = item["prompt"]
        if not isinstance(payload, dict) or set(payload) != {"target_criterion", "ratings"}:
            raise ValueError(
                "Prompt payload must contain exactly target_criterion and ratings."
            )
        if payload["target_criterion"] != item["criterion"]:
            raise ValueError("Prompt criterion and target_criterion do not match.")
        if not isinstance(payload["ratings"], list) or not payload["ratings"]:
            raise ValueError("Prompt ratings must be a non-empty list.")

        prompts.append(
            PromptRecord(
                entity_id=str(item["entity_id"]),
                criterion=str(item["criterion"]),
                ratings=payload["ratings"],
            )
        )
    return prompts


def validate_prompt_grid(
    prompts: Sequence[PromptRecord],
    dataset: str,
) -> None:
    criteria = list(DATASET_COLUMNS[dataset]["criteria"])
    seen = set()
    entity_ids = []
    seen_entities = set()

    for prompt in prompts:
        if prompt.criterion not in criteria:
            raise ValueError(f"Unknown target criterion: {prompt.criterion}")
        key = (prompt.entity_id, prompt.criterion)
        if key in seen:
            raise ValueError(
                f"Duplicate prompt for entity_id={prompt.entity_id}, criterion={prompt.criterion}."
            )
        seen.add(key)
        if prompt.entity_id not in seen_entities:
            seen_entities.add(prompt.entity_id)
            entity_ids.append(prompt.entity_id)

    if not entity_ids:
        raise ValueError("No prompt records were provided.")

    missing = [
        (entity_id, criterion)
        for entity_id in entity_ids
        for criterion in criteria
        if (entity_id, criterion) not in seen
    ]
    if missing:
        raise ValueError(f"Criterion-specific prompt grid is incomplete. Missing: {missing[:20]}")


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")
    from openai import OpenAI

    return OpenAI(api_key=api_key)


def parse_profile_response(text: str) -> str:
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {"summarization"}:
        raise ValueError(
            "Profile response must be a JSON object with exactly one field: summarization."
        )
    summarization = obj["summarization"]
    if not isinstance(summarization, str) or not summarization.strip():
        raise ValueError("Profile summarization must be a non-empty string.")
    return summarization.strip()


def call_chat_profile(
    client,
    prompt: PromptRecord,
    system_prompt: str,
    chat_model: str,
) -> str:
    user_content = json.dumps(
        _prompt_payload(prompt),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    completion = client.chat.completions.create(
        model=chat_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    text = completion.choices[0].message.content
    if text is None:
        raise ValueError("The chat model returned an empty response.")
    return parse_profile_response(text)


def generate_profiles(
    prompts: List[PromptRecord],
    dataset: str,
    entity: EntityType,
    out_file: Path,
    system_prompt_file: Optional[Path],
    chat_model: str,
) -> List[Dict[str, str]]:
    validate_prompt_grid(prompts, dataset)
    client = get_openai_client()
    system_prompt = load_system_prompt(system_prompt_file, dataset, entity)
    id_key = "UserID" if entity == "user" else "ItemID"

    profiles: List[Dict[str, str]] = []
    for index, prompt in enumerate(prompts, start=1):
        print(
            f"[INFO] Generating {entity} profile {index}/{len(prompts)}; "
            f"id={prompt.entity_id}; criterion={prompt.criterion}"
        )
        summarization = call_chat_profile(
            client=client,
            prompt=prompt,
            system_prompt=system_prompt,
            chat_model=chat_model,
        )
        profiles.append(
            {
                id_key: prompt.entity_id,
                "criterion": prompt.criterion,
                "summarization": summarization,
            }
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(profiles, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    return profiles


def load_profiles(profile_file: Path) -> List[Dict[str, str]]:
    if not profile_file.exists():
        raise FileNotFoundError(f"Profile file not found: {profile_file}")
    data = json.loads(profile_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Profile file must contain a JSON list.")
    return data


def call_embedding(client, text: str, embedding_model: str) -> np.ndarray:
    response = client.embeddings.create(model=embedding_model, input=text)
    embedding = np.asarray(response.data[0].embedding, dtype=np.float32)
    if embedding.ndim != 1 or embedding.size == 0:
        raise ValueError("Embedding API returned an invalid embedding vector.")
    return embedding


def _validate_and_index_profiles(
    profiles: List[Dict[str, str]],
    entity: EntityType,
    criteria: Sequence[str],
):
    id_key = "UserID" if entity == "user" else "ItemID"
    profile_map: Dict[Tuple[str, str], str] = {}
    entity_ids: List[str] = []
    seen_entities = set()

    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("Every profile must be a JSON object.")
        if set(profile) != {id_key, "criterion", "summarization"}:
            raise ValueError(
                f"Every {entity} profile must contain exactly {id_key}, criterion, and summarization."
            )
        entity_id = str(profile[id_key])
        criterion = str(profile["criterion"])
        summarization = profile["summarization"]
        if criterion not in criteria:
            raise ValueError(f"Unknown criterion in profile file: {criterion}")
        if not isinstance(summarization, str) or not summarization.strip():
            raise ValueError("Profile summarization must be a non-empty string.")
        key = (entity_id, criterion)
        if key in profile_map:
            raise ValueError(f"Duplicate profile for {id_key}={entity_id}, criterion={criterion}.")
        profile_map[key] = summarization.strip()
        if entity_id not in seen_entities:
            seen_entities.add(entity_id)
            entity_ids.append(entity_id)

    expected_count = len(entity_ids) * len(criteria)
    if len(profile_map) != expected_count:
        missing = [
            (entity_id, criterion)
            for entity_id in entity_ids
            for criterion in criteria
            if (entity_id, criterion) not in profile_map
        ]
        raise ValueError(f"Criterion-specific profile grid is incomplete. Missing: {missing[:20]}")

    return entity_ids, profile_map


def generate_embeddings(
    profiles: List[Dict[str, str]],
    dataset: str,
    entity: EntityType,
    out_prefix: Path,
    embedding_model: str,
) -> np.ndarray:
    client = get_openai_client()
    criteria = list(DATASET_COLUMNS[dataset]["criteria"])
    entity_ids, profile_map = _validate_and_index_profiles(profiles, entity, criteria)

    entity_embeddings: List[np.ndarray] = []
    embedding_dim = None
    total = len(entity_ids) * len(criteria)
    current = 0

    for entity_id in entity_ids:
        criterion_embeddings = []
        for criterion in criteria:
            current += 1
            print(
                f"[INFO] Generating embedding {current}/{total}; "
                f"{entity}={entity_id}; criterion={criterion}"
            )
            embedding = call_embedding(
                client=client,
                text=profile_map[(entity_id, criterion)],
                embedding_model=embedding_model,
            )
            if embedding_dim is None:
                embedding_dim = embedding.size
            if embedding.size != embedding_dim:
                raise ValueError("Embedding dimension changed within one generation run.")
            criterion_embeddings.append(embedding)
        entity_embeddings.append(np.stack(criterion_embeddings, axis=0))

    if not entity_embeddings:
        raise ValueError("No profiles were provided for embedding generation.")

    array = np.stack(entity_embeddings, axis=0).astype(np.float32)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_prefix) + ".npy", array)
    out_prefix.with_name(out_prefix.name + "_ids.json").write_text(
        json.dumps(entity_ids, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    out_prefix.with_name(out_prefix.name + "_criteria.json").write_text(
        json.dumps(criteria, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return array


def pipeline_for_entity(args: argparse.Namespace, entity: EntityType) -> None:
    dataset = args.dataset.upper()
    out_dir = Path(args.output_dir) / dataset / entity
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_file = out_dir / f"{entity}_prompts_{dataset}.json"
    profile_file = out_dir / f"{entity}_profiles_{dataset}.json"
    embedding_prefix = out_dir / f"{entity}_profiles_np_{dataset}"

    prompts = None
    if args.make_prompts:
        df = read_train_only_file(Path(args.train_file))
        prompts = build_entity_prompts(df=df, dataset=dataset, entity=entity)
        save_prompts(prompts, prompt_file)
        print(f"[OK] Saved {len(prompts)} {entity} criterion prompts to {prompt_file}")

    if args.generate_profiles:
        if prompts is None:
            prompts = load_prompts(prompt_file)
        if entity == "user":
            system_prompt_file = Path(args.user_system_prompt) if args.user_system_prompt else None
        else:
            system_prompt_file = Path(args.item_system_prompt) if args.item_system_prompt else None
        profiles = generate_profiles(
            prompts=prompts,
            dataset=dataset,
            entity=entity,
            out_file=profile_file,
            system_prompt_file=system_prompt_file,
            chat_model=args.chat_model,
        )
        print(f"[OK] Saved {len(profiles)} {entity} criterion profiles to {profile_file}")

    if args.generate_embeddings:
        profiles = load_profiles(profile_file)
        array = generate_embeddings(
            profiles=profiles,
            dataset=dataset,
            entity=entity,
            out_prefix=embedding_prefix,
            embedding_model=args.embedding_model,
        )
        print(f"[OK] Saved {entity} embeddings to {embedding_prefix}.npy; shape={array.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train-only criterion-specific LLM profile pipeline for S2R-LMG."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["TA", "YM", "RB", "ta", "ym", "rb"],
    )
    parser.add_argument(
        "--train_file",
        required=True,
        help="Train-only raw CSV produced by data/preprocess.py.",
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

    args = parser.parse_args()
    if not (args.make_prompts or args.generate_profiles or args.generate_embeddings):
        raise ValueError(
            "No action specified. Use one or more of --make_prompts, --generate_profiles, "
            "or --generate_embeddings."
        )
    return args


def main() -> None:
    args = parse_args()
    print("[INFO] Train-only criterion-specific profile pipeline.")
    print(f"[INFO] Dataset={args.dataset.upper()} | Entity={args.entity}")
    print(f"[INFO] Train file={args.train_file}")
    print(f"[INFO] Output root={args.output_dir}")

    entities: Iterable[EntityType]
    if args.entity == "both":
        entities = ["user", "item"]
    else:
        entities = [args.entity]

    for entity in entities:
        pipeline_for_entity(args, entity)


if __name__ == "__main__":
    main()
