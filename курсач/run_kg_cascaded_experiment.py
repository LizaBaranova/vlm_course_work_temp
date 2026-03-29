"""
Experiment: KG Cascaded Two-Stage Inference with Class-Calibrated Prompting.

Motivation
----------
Baseline models suffer from "dominant-class collapse":
  - rigidity_class → always "rigid"  (accuracy 80%, macro F1 ~22%)
  - state_of_matter → always "solid" (accuracy 100%, macro F1 ~14%)
  - glossiness / surface_roughness / friction / shape → mode-seeking predictions

This experiment combines three techniques to maximise **macro F1** on hard properties:

1. Two-stage cascaded inference
   Stage 1 – anchor properties (visually accessible, high baseline accuracy):
       main_material, metallic_appearance, transparency_class, state_of_matter
   Stage 2 – derived properties (conditioned on stage-1 predictions + KG):
       glossiness_class, surface_roughness_class, friction_class, shape_class,
       rigidity_class, breakable

2. KG statistical priors
   For each (material, property) pair, compute the frequency distribution over
   training examples.  Include this as a calibrated hint, e.g.:
       "Objects made of plastic in training:
         glossiness → glossy (6), semi_glossy (4), matte (1)"
   This counters the prior bias and forces the model to consider minority classes.

3. Class-balance CoT prompt
   Explicitly instruct the model NOT to default to the most common class.
   Ask it to reason step-by-step, then commit to ONE value.

Supports both local (3B) and remote 72B (Hyperbolic) inference.
Remote: set USE_REMOTE_INFERENCE=True and HYPERBOLIC_API_KEY env variable.

Results saved to expirements/qwen_kg_cascaded_property_metrics.csv
"""
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    MODEL_KG,
    MODEL_KG_REMOTE,
    USE_REMOTE_INFERENCE,
    RESULTS_DIR,
    TARGET_PROPERTIES,
    PROPERTY_VALUES,
)
from dataset_utils import build_dataset_split
from knowledge_graph import KnowledgeGraph
from metrics import compute_property_metrics, save_metrics_csv
from prompts import parse_response


# ─── Property ordering: anchors first, then derived ───────────────────────────

ANCHOR_PROPS = [
    ("intrinsic", "main_material",       "categorical"),
    ("intrinsic", "metallic_appearance", "boolean"),
    ("intrinsic", "transparency_class",  "categorical"),
    ("intrinsic", "state_of_matter",     "categorical"),
]

DERIVED_PROPS = [
    ("intrinsic",  "glossiness_class",        "categorical"),
    ("intrinsic",  "surface_roughness_class", "categorical"),
    ("intrinsic",  "friction_class",          "categorical"),
    ("intrinsic",  "shape_class",             "categorical"),
    ("intrinsic",  "rigidity_class",          "categorical"),
    ("affordance", "breakable",              "boolean"),
]


# ─── KG prior: material × property → value counts ────────────────────────────

def build_material_priors(kg: KnowledgeGraph) -> Dict[str, Dict[str, Dict[str, int]]]:
    """
    Returns {material: {prop_key: {value: count}}}
    from training data.
    """
    priors: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    annotations_by_id = {item["obj_id"]: item for item in kg.train_items}

    for item in kg.train_items:
        material = item["properties"].get("intrinsic.main_material")
        if material is None or material == "unknown":
            continue
        for group, prop, _ in TARGET_PROPERTIES:
            key = f"{group}.{prop}"
            val = item["properties"].get(key)
            if val and val != "unknown":
                priors[material][key][val] += 1
    return priors


def format_material_prior(
    priors: Dict[str, Dict[str, Dict[str, int]]],
    material: str,
    prop_key: str,
    top_n: int = 4,
) -> str:
    """
    Return a string like:
      "Training objects made of plastic → glossiness: glossy(6), semi_glossy(4), matte(1)"
    """
    counts = priors.get(material, {}).get(prop_key, {})
    if not counts:
        return ""
    sorted_vals = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    dist = ", ".join(f"{v}({c})" for v, c in sorted_vals)
    prop_short = prop_key.split(".")[-1]
    return f"Training objects made of {material} → {prop_short}: {dist}"


# ─── Prompt builders ──────────────────────────────────────────────────────────

def build_anchor_prompt(prop_key: str, few_shot_context: str = "") -> str:
    values = PROPERTY_VALUES[prop_key]
    vals_str = " | ".join(values)
    ctx = f"\n{few_shot_context}\n" if few_shot_context else ""
    return (
        f"Examine this product image carefully.{ctx}\n"
        f"What is the {prop_key.split('.')[-1].replace('_', ' ')} of this object?\n"
        f"Allowed values: {vals_str}\n"
        f"Reply with ONLY the single best matching value. No explanation."
    )


def build_derived_prompt(
    prop_key: str,
    anchor_preds: Dict[str, str],
    material_prior_str: str,
    few_shot_context: str = "",
) -> str:
    """
    Build a class-calibrated CoT prompt for a derived property.
    Includes: anchor context, KG statistical prior, diversity instruction.
    """
    values = PROPERTY_VALUES[prop_key]
    vals_str = " | ".join(values)
    prop_name = prop_key.split(".")[-1].replace("_", " ")

    # Anchor context block
    anchor_lines = []
    for k, v in anchor_preds.items():
        if v is not None:
            short = k.split(".")[-1].replace("_", " ")
            anchor_lines.append(f"  • {short}: {v}")
    anchor_block = "Known properties of this object:\n" + "\n".join(anchor_lines) if anchor_lines else ""

    # Prior block
    prior_block = f"Domain knowledge: {material_prior_str}" if material_prior_str else ""

    # Few-shot block
    fs_block = few_shot_context if few_shot_context else ""

    context = "\n\n".join(b for b in [anchor_block, prior_block, fs_block] if b)

    return (
        f"Examine this product image carefully.\n\n"
        f"{context}\n\n"
        f"Based on the image AND the context above, predict the {prop_name}.\n"
        f"Allowed values: {vals_str}\n\n"
        f"IMPORTANT: Do not default to the most common class.\n"
        f"Reason briefly (1-2 sentences), then write:\n"
        f"Answer: <value>\n"
        f"(The value must be exactly one of the allowed values.)"
    )


def parse_derived_response(response: str, prop_key: str) -> Optional[str]:
    """
    Parse response that may contain 'Answer: <value>'.
    Falls back to generic parse_response.
    """
    import re
    match = re.search(r"answer\s*[:\-]\s*(\S+)", response.lower())
    if match:
        candidate = match.group(1).strip(".,;:\"'")
        valid = PROPERTY_VALUES.get(prop_key, [])
        if candidate in valid:
            return candidate
        # Try prefix match
        for v in sorted(valid, key=len, reverse=True):
            if candidate.startswith(v) or v.startswith(candidate):
                return v
    return parse_response(response, prop_key)


# ─── Inference backends ───────────────────────────────────────────────────────

def load_local_model(model_name: str):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading local model {model_name} on {device} ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    return model, processor, device


def local_inference(model, processor, device, image_path: str, question: str) -> str:
    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": question},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    resp = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return resp.strip()


def remote_inference(image_path: str, question: str, model_id: str) -> str:
    """
    Call Hyperbolic vision API (OpenAI-compatible).
    Requires env variable: HYPERBOLIC_API_KEY
    """
    import base64
    import requests

    api_key = os.environ.get("HYPERBOLIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("HYPERBOLIC_API_KEY env variable is not set.")

    # Parse model name: strip ':hyperbolic' suffix
    clean_model = model_id.replace(":hyperbolic", "")

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    payload = {
        "model": clean_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": question},
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    }

    resp = requests.post(
        "https://api.hyperbolic.xyz/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ─── Main experiment ──────────────────────────────────────────────────────────

def run_kg_cascaded_experiment():
    print("=" * 60)
    print("KG CASCADED TWO-STAGE EXPERIMENT")
    print("=" * 60)

    # Select model
    if USE_REMOTE_INFERENCE:
        model_label = MODEL_KG_REMOTE.replace(":hyperbolic", "").split("/")[-1]
        print(f"Backend: remote  ({MODEL_KG_REMOTE})")
        infer = lambda img, q: remote_inference(img, q, MODEL_KG_REMOTE)
    else:
        model_label = MODEL_KG.split("/")[-1]
        print(f"Backend: local ({MODEL_KG})")
        model, processor, device = load_local_model(MODEL_KG)
        infer = lambda img, q: local_inference(model, processor, device, img, q)

    # Build KG + priors
    print("\nBuilding knowledge graph ...")
    kg = KnowledgeGraph()
    kg.build_from_train()
    material_priors = build_material_priors(kg)
    print(f"  KG nodes={kg.G.number_of_nodes()}, edges={kg.G.number_of_edges()}")
    print(f"  Material priors for {len(material_priors)} materials")

    # Load val set
    val_items = build_dataset_split("val")
    print(f"\nValidation items: {len(val_items)}")

    # Storage: {prop_key: (preds, gts)}
    all_preds: Dict[str, List[Optional[str]]] = {
        f"{g}.{p}": [] for g, p, _ in TARGET_PROPERTIES
    }
    all_gts: Dict[str, List[Optional[str]]] = {
        f"{g}.{p}": [] for g, p, _ in TARGET_PROPERTIES
    }

    all_props_ordered = ANCHOR_PROPS + DERIVED_PROPS
    total = len(val_items) * len(all_props_ordered)
    done = 0

    for item in val_items:
        image_path = item["image_path"]
        caption    = item["caption"]
        similar    = kg.retrieve_similar(caption, top_k=3)

        # ── Stage 1: anchor properties ────────────────────────────────────────
        stage1_preds: Dict[str, Optional[str]] = {}

        for group, prop, vtype in ANCHOR_PROPS:
            prop_key = f"{group}.{prop}"
            gt = item["properties"].get(prop_key)
            few_shot = kg.format_few_shot_context(similar, prop_key)
            question = build_anchor_prompt(prop_key, few_shot)

            try:
                raw = infer(image_path, question)
                pred = parse_response(raw, prop_key)
            except Exception as e:
                print(f"  [WARN] {item['obj_id']}/{prop_key}: {e}")
                pred = None

            stage1_preds[prop_key] = pred
            all_preds[prop_key].append(pred)
            all_gts[prop_key].append(gt)
            done += 1

        # ── Stage 2: derived properties ───────────────────────────────────────
        predicted_material = stage1_preds.get("intrinsic.main_material")

        for group, prop, vtype in DERIVED_PROPS:
            prop_key = f"{group}.{prop}"
            gt = item["properties"].get(prop_key)

            # KG material prior
            prior_str = ""
            if predicted_material:
                prior_str = format_material_prior(
                    material_priors, predicted_material, prop_key
                )

            # Few-shot: bias toward different similar objects to increase diversity
            few_shot = kg.format_few_shot_context(similar, prop_key)

            question = build_derived_prompt(
                prop_key,
                anchor_preds=stage1_preds,
                material_prior_str=prior_str,
                few_shot_context=few_shot,
            )

            try:
                raw = infer(image_path, question)
                pred = parse_derived_response(raw, prop_key)
            except Exception as e:
                print(f"  [WARN] {item['obj_id']}/{prop_key}: {e}")
                pred = None

            all_preds[prop_key].append(pred)
            all_gts[prop_key].append(gt)
            done += 1

        if done % 50 == 0 or done == total:
            print(f"  Progress: {done}/{total}  ({100*done//total}%)")

    # ── Compute metrics ───────────────────────────────────────────────────────
    rows = []
    for group, prop, vtype in all_props_ordered:
        prop_key = f"{group}.{prop}"
        m = compute_property_metrics(
            all_preds[prop_key],
            all_gts[prop_key],
            PROPERTY_VALUES[prop_key],
        )
        rows.append({"property": prop_key, "group": group, "value_type": vtype, **m})

    csv_name = f"qwen_kg_cascaded_{model_label}_property_metrics.csv"
    output_path = os.path.join(RESULTS_DIR, csv_name)
    save_metrics_csv(rows, output_path)

    print("\nKG Cascaded experiment complete.")
    _print_summary(rows)


def _print_summary(rows: list) -> None:
    print(f"\n{'Property':<42} {'Accuracy':>9} {'MacroF1':>9} {'Coverage':>9}")
    print("-" * 73)
    stage = "ANCHOR"
    anchor_keys = {f"{g}.{p}" for g, p, _ in ANCHOR_PROPS}
    for r in rows:
        new_stage = "ANCHOR" if r["property"] in anchor_keys else "DERIVED"
        if new_stage != stage:
            print(f"  {'─── Stage 2 (derived) ───'}")
            stage = new_stage
        print(
            f"  {r['property']:<40} "
            f"{r['accuracy_pct']:>8.1f}% "
            f"{r['macro_f1_pct']:>8.1f}% "
            f"{r['coverage_pct']:>8.1f}%"
        )
    avg_acc = sum(r["accuracy_pct"] for r in rows) / len(rows)
    avg_f1  = sum(r["macro_f1_pct"] for r in rows) / len(rows)
    print("-" * 73)
    print(f"  {'AVERAGE':<40} {avg_acc:>8.1f}% {avg_f1:>8.1f}%")


if __name__ == "__main__":
    run_kg_cascaded_experiment()
