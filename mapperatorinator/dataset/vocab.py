"""Build a from-scratch tokenizer. The token layout is fixed; the mapper and descriptor tables come from the training data."""
import json
from pathlib import Path

from pandas import DataFrame

from mapperatorinator.config import TrainConfig
from mapperatorinator.dataset.metadata import load_mmrs_metadata, filter_mmrs_metadata
from mapperatorinator.tokenizer import StyleIndex, Tokenizer


def build_tokenizer(args: TrainConfig) -> Tokenizer:
    return Tokenizer(args, style=load_style_index(args))


def load_style_index(args: TrainConfig) -> StyleIndex:
    """Index mappers and descriptors from the train split (mmrs) or the bundled/HF tables (web)."""
    style = StyleIndex()
    metadata = _train_metadata(args) if args.data.dataset_type == "mmrs" else None

    if args.data.dataset_type == "web":
        _index_mappers_web(style, args)
    elif args.data.dataset_type == "mmrs":
        _index_mappers_mmrs(style, metadata)

    if args.data.descriptor_source == "web":
        _index_descriptors_web(style, args)
    elif args.data.dataset_type == "mmrs":
        _index_descriptors_mmrs(style, args, metadata)
    return style


def _train_metadata(args: TrainConfig) -> DataFrame:
    return filter_mmrs_metadata(
        load_mmrs_metadata(args.data.train_dataset_path),
        start=args.data.train_dataset_start,
        end=args.data.train_dataset_end,
        ranked_statuses=args.data.ranked_statuses,
        min_year=args.data.min_year,
        max_year=args.data.max_year,
        min_difficulty=args.data.min_difficulty,
        max_difficulty=args.data.max_difficulty,
    )


def _index_mappers_web(style: StyleIndex, args: TrainConfig) -> None:
    if not getattr(args.data, "mappers_path", None):
        raise ValueError("mappers_path not found in args")
    path = Path(args.data.mappers_path)
    if not path.exists():
        raise ValueError(f"mappers_path {path} not found")

    with open(path, 'r') as file:
        data = json.load(file)
    for beatmap_id in data:
        style.beatmap_mapper[int(beatmap_id)] = data[beatmap_id]

    unique_user_ids = list(set(style.beatmap_mapper.values()))
    style.mapper_idx = {user_id: idx for idx, user_id in enumerate(unique_user_ids)}


def _index_mappers_mmrs(style: StyleIndex, metadata: DataFrame) -> None:
    style.beatmap_mapper = metadata.reset_index().set_index(["Id"])["UserId"].to_dict()
    unique_user_ids = metadata["UserId"].unique().tolist()
    style.mapper_idx = {user_id: idx for idx, user_id in enumerate(unique_user_ids)}


def _index_descriptors_mmrs(style: StyleIndex, args: TrainConfig, metadata: DataFrame) -> None:
    if args.data.descriptor_source != "user_tags":
        raise ValueError(f"descriptor_source {args.data.descriptor_source} not supported")

    def filter_tags(row):
        # Keep tags voted for at least min_top_tag_count times; None drops the beatmap
        ids = [t for t, c in zip(row['TopTagIds'], row['TopTagCounts']) if c >= args.data.min_top_tag_count]
        return ids or None

    _index_user_tags(style, args)
    style.beatmap_descriptors = (metadata.reset_index().set_index(["Id"])[["TopTagIds", "TopTagCounts"]]
                                 .apply(filter_tags, axis=1).dropna().to_dict())


def _index_descriptors_web(style: StyleIndex, args: TrainConfig) -> None:
    from datasets import load_dataset
    _index_user_tags(style, args)

    tags_ds = load_dataset(args.data.descriptors_path, split="train")
    df = tags_ds.to_pandas()
    id_col = df.columns[0]
    df_long = df.melt(id_vars=[id_col], var_name='tag', value_name='votes')
    df_filtered = df_long[df_long['votes'] >= args.data.min_top_tag_count].copy()
    df_filtered.sort_values(by=[id_col, 'votes'], ascending=[True, False], inplace=True)
    df_filtered["tag"] = (
        df_filtered["tag"]
        .map(style.descriptor_idx)  # tag name -> id
        .fillna(style.num_descriptor_classes)  # unknown tag fallback
        .astype(int)
    )
    style.beatmap_descriptors = df_filtered.groupby(id_col)['tag'].apply(list).to_dict()


def _index_user_tags(style: StyleIndex, args: TrainConfig) -> None:
    """Load the tag vocabulary: a JSON file {"tags": [{"id": tag_idx, "name": tag_name}, ...]}."""
    path = Path(args.data.tags_metadata_path)
    if not path.exists():
        raise ValueError(f"tags_metadata_path {path} not found")
    with open(path, 'r', encoding="utf-8") as file:
        tags = json.load(file)["tags"]
    style.descriptor_idx = {tag["name"]: tag["id"] for tag in tags}
    style.num_descriptor_classes = max(style.descriptor_idx.values()) + 1
