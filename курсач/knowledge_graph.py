"""
Knowledge Graph construction from training annotations.

Graph structure (NetworkX DiGraph):
  Nodes:
    - ObjectNode  : id=obj_id,       type="object",   attrs: caption, obj_id
    - MaterialNode: id=material,     type="material"
    - PropValNode : id="prop::value" type="prop_value", attrs: prop, value

  Edges:
    - object  → material        label="has_material"
    - object  → prop_value      label="has_property"
    - material→ prop_value      label="implies_property" (with weight = frequency)

Retrieval:
  Given a query caption + optional material hint, find the k most similar
  training objects by Jaccard similarity on caption tokens, then return
  their known property values as few-shot context strings.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import networkx as nx

from config import TARGET_PROPERTIES
from dataset_utils import build_dataset_split, get_property_gt, load_annotations, load_split_ids, TRAIN_IDS_PATH


# ─── helpers ─────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z]+", text.lower()))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# ─── KnowledgeGraph class ─────────────────────────────────────────────────────

class KnowledgeGraph:
    """Build and query the physics-property KG from training data."""

    def __init__(self) -> None:
        self.G: nx.DiGraph = nx.DiGraph()
        self.train_items: List[dict] = []
        self._caption_tokens: Dict[str, set] = {}

    # ── construction ──────────────────────────────────────────────────────────

    def build_from_train(self) -> None:
        """Load training split and populate the graph."""
        self.train_items = build_dataset_split("train")
        annotations = load_annotations()
        train_ids = set(load_split_ids(TRAIN_IDS_PATH))

        for item in self.train_items:
            obj_id = item["obj_id"]
            caption = item["caption"]
            tokens = _tokenize(caption)
            self._caption_tokens[obj_id] = tokens

            # Object node
            self.G.add_node(obj_id, type="object", caption=caption, obj_id=obj_id)

            # Material node + edge
            ann = annotations.get(obj_id, {})
            material = ann.get("groups", {}).get("intrinsic", {}).get("main_material")
            if material and material not in ("unknown", None):
                mat_id = f"material::{material}"
                self.G.add_node(mat_id, type="material", name=material)
                self.G.add_edge(obj_id, mat_id, label="has_material")

            # Property-value nodes + edges
            for group, prop, _vtype in TARGET_PROPERTIES:
                key = f"{group}.{prop}"
                gt = item["properties"].get(key)
                if gt is None:
                    continue
                pv_id = f"prop::{key}::{gt}"
                self.G.add_node(pv_id, type="prop_value", prop=key, value=gt)
                self.G.add_edge(obj_id, pv_id, label="has_property")

                # material → prop_value (aggregate)
                if material and material not in ("unknown", None):
                    mat_id = f"material::{material}"
                    if self.G.has_edge(mat_id, pv_id):
                        self.G[mat_id][pv_id]["weight"] += 1
                    else:
                        self.G.add_edge(mat_id, pv_id, label="implies_property", weight=1)

        # Compute material → property prior (most common value per property)
        self._material_property_prior: Dict[str, Dict[str, str]] = {}
        for node, data in self.G.nodes(data=True):
            if data.get("type") != "material":
                continue
            material_name = data["name"]
            prop_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for _, pv_id, edata in self.G.out_edges(node, data=True):
                if edata.get("label") == "implies_property":
                    pv_data = self.G.nodes[pv_id]
                    prop_counts[pv_data["prop"]][pv_data["value"]] += edata.get("weight", 1)
            self._material_property_prior[material_name] = {
                prop: max(vals, key=vals.get)
                for prop, vals in prop_counts.items()
            }

    # ── retrieval ─────────────────────────────────────────────────────────────

    def retrieve_similar(
        self,
        caption: str,
        material_hint: Optional[str] = None,
        top_k: int = 3,
    ) -> List[dict]:
        """
        Return top_k most similar training items as context dicts.
        Each dict has: obj_id, caption, properties (only known values).
        """
        query_tokens = _tokenize(caption)
        scored = []
        for item in self.train_items:
            oid = item["obj_id"]
            tokens = self._caption_tokens.get(oid, set())
            score = _jaccard(query_tokens, tokens)
            # Bonus if material hint matches
            if material_hint:
                mat_id = f"material::{material_hint}"
                if self.G.has_edge(oid, mat_id):
                    score += 0.3
            scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_material_prior(
        self, material: str, prop_key: str
    ) -> Optional[str]:
        """Return the most common value for (material, prop) in training data."""
        return self._material_property_prior.get(material, {}).get(prop_key)

    def format_few_shot_context(
        self,
        similar_items: List[dict],
        prop_key: str,
    ) -> str:
        """
        Build a few-shot context string from similar training objects.
        """
        lines = []
        for item in similar_items:
            gt = item["properties"].get(prop_key)
            if gt is None:
                continue
            lines.append(f'  - Object: "{item["caption"]}" → {prop_key.split(".")[-1]}: {gt}')
        if not lines:
            return ""
        return "Similar known objects:\n" + "\n".join(lines)
