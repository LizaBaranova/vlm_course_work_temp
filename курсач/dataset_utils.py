"""Dataset loading and annotation utilities."""
import json
import os
from typing import Dict, List, Optional, Tuple

from config import (
    ANNOTATIONS_PATH,
    PHOTOS_DIR,
    TRAIN_IDS_PATH,
    VAL_IDS_PATH,
    TARGET_PROPERTIES,
)


def load_annotations() -> Dict[str, dict]:
    """Return {obj_id: annotation_dict} for all 150 items."""
    items = {}
    with open(ANNOTATIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ann = json.loads(line)
            items[ann["obj_id"]] = ann
    return items


def load_split_ids(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def get_image_path(obj_id: str) -> str:
    return os.path.join(PHOTOS_DIR, f"{obj_id}.png")


def get_property_gt(annotation: dict, group: str, prop: str) -> Optional[str]:
    """
    Return the ground-truth value for (group, prop) as a lowercase string,
    or None if not available / marked unknown.
    """
    value = annotation.get("groups", {}).get(group, {}).get(prop)
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    s = str(value).lower().strip()
    if s in ("unknown", "none", "null", ""):
        return None
    return s


def build_dataset_split(split: str) -> List[dict]:
    """
    Return a list of dicts with keys:
        obj_id, caption, image_path, properties
    where properties = {prop_key: gt_value_or_None}
    """
    annotations = load_annotations()
    if split == "train":
        ids = load_split_ids(TRAIN_IDS_PATH)
    else:
        ids = load_split_ids(VAL_IDS_PATH)

    items = []
    for obj_id in ids:
        if obj_id not in annotations:
            continue
        ann = annotations[obj_id]
        image_path = get_image_path(obj_id)
        if not os.path.exists(image_path):
            continue
        props = {}
        for group, prop, _vtype in TARGET_PROPERTIES:
            key = f"{group}.{prop}"
            props[key] = get_property_gt(ann, group, prop)
        items.append({
            "obj_id": obj_id,
            "caption": ann.get("caption", ""),
            "image_path": image_path,
            "properties": props,
        })
    return items


def build_lora_training_pairs() -> List[Tuple[str, str, str, str]]:
    """
    Return list of (image_path, prop_key, question_str, answer_str)
    for all (train_item × property) combinations where gt is known.
    """
    from prompts import build_property_question

    train_items = build_dataset_split("train")
    pairs = []
    for item in train_items:
        for group, prop, _vtype in TARGET_PROPERTIES:
            key = f"{group}.{prop}"
            gt = item["properties"].get(key)
            if gt is None:
                continue
            question = build_property_question(key)
            pairs.append((item["image_path"], key, question, gt))
    return pairs
