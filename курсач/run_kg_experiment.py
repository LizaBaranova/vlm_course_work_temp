"""
Experiment: Knowledge-Graph-enhanced few-shot prompting with Qwen2.5-VL-3B.

For each validation object × property:
  1. Retrieve similar training objects from the KG
  2. Format their known values as few-shot context
  3. Query Qwen2.5-VL-3B-Instruct with the enriched prompt
  4. Parse the response to a valid enum value

Results are saved to expirements/qwen2_5_vl_3b_kg_property_metrics.csv
"""
import os
import sys
import time
from typing import Dict, List, Optional

import torch

# Make sure we can import local modules
sys.path.insert(0, os.path.dirname(__file__))

from config import (
    MODEL_KG,
    RESULTS_DIR,
    TARGET_PROPERTIES,
    PROPERTY_VALUES,
)
from dataset_utils import build_dataset_split
from knowledge_graph import KnowledgeGraph
from metrics import compute_property_metrics, save_metrics_csv
from prompts import build_property_question, parse_response


# ─── Model loading ────────────────────────────────────────────────────────────

def load_model(model_name: str):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {model_name} on {device} ...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    return model, processor, device


# ─── Single inference call ────────────────────────────────────────────────────

def run_inference(
    model,
    processor,
    device: str,
    image_path: str,
    question: str,
    max_new_tokens: int = 32,
) -> str:
    from PIL import Image

    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": question},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # Decode only the newly generated tokens
    input_len = inputs["input_ids"].shape[1]
    generated = output_ids[0][input_len:]
    response = processor.decode(generated, skip_special_tokens=True)
    return response.strip()


# ─── Main experiment ──────────────────────────────────────────────────────────

def run_kg_experiment():
    # 1. Build KG from training data
    print("Building knowledge graph from training data ...")
    kg = KnowledgeGraph()
    kg.build_from_train()
    print(f"  KG nodes: {kg.G.number_of_nodes()}, edges: {kg.G.number_of_edges()}")

    # 2. Load model
    model, processor, device = load_model(MODEL_KG)

    # 3. Load validation items
    val_items = build_dataset_split("val")
    print(f"Validation items: {len(val_items)}")

    # 4. Collect predictions per property
    # predictions[prop_key] = list of (pred, gt)
    all_preds: Dict[str, List] = {
        f"{g}.{p}": [] for g, p, _ in TARGET_PROPERTIES
    }
    all_gts: Dict[str, List] = {
        f"{g}.{p}": [] for g, p, _ in TARGET_PROPERTIES
    }

    total = len(val_items) * len(TARGET_PROPERTIES)
    done = 0

    for item in val_items:
        image_path = item["image_path"]
        caption    = item["caption"]
        obj_id     = item["obj_id"]

        # Retrieve similar training objects once per item
        similar = kg.retrieve_similar(caption, top_k=3)

        for group, prop, vtype in TARGET_PROPERTIES:
            prop_key = f"{group}.{prop}"
            gt = item["properties"].get(prop_key)

            # Build few-shot context from KG
            few_shot = kg.format_few_shot_context(similar, prop_key)
            question = build_property_question(prop_key, few_shot_context=few_shot)

            # Inference
            try:
                raw_response = run_inference(
                    model, processor, device, image_path, question
                )
            except Exception as e:
                print(f"  [WARN] inference error for {obj_id}/{prop_key}: {e}")
                raw_response = ""

            pred = parse_response(raw_response, prop_key)

            all_preds[prop_key].append(pred)
            all_gts[prop_key].append(gt)

            done += 1
            if done % 20 == 0:
                print(f"  Progress: {done}/{total}")

    # 5. Compute metrics and save
    rows = []
    for group, prop, vtype in TARGET_PROPERTIES:
        prop_key = f"{group}.{prop}"
        preds = all_preds[prop_key]
        gts   = all_gts[prop_key]
        valid_vals = PROPERTY_VALUES[prop_key]

        m = compute_property_metrics(preds, gts, valid_vals)
        rows.append({
            "property":   prop_key,
            "group":      group,
            "value_type": vtype,
            **m,
        })

    output_path = os.path.join(RESULTS_DIR, "qwen2_5_vl_3b_kg_property_metrics.csv")
    save_metrics_csv(rows, output_path)
    print("\nKG experiment complete.")
    _print_summary(rows)


def _print_summary(rows: list) -> None:
    print(f"\n{'Property':<40} {'Accuracy':>9} {'MacroF1':>9} {'Coverage':>9}")
    print("-" * 70)
    for r in rows:
        print(
            f"{r['property']:<40} "
            f"{r['accuracy_pct']:>8.1f}% "
            f"{r['macro_f1_pct']:>8.1f}% "
            f"{r['coverage_pct']:>8.1f}%"
        )
    avg_acc = sum(r["accuracy_pct"] for r in rows) / len(rows)
    avg_f1  = sum(r["macro_f1_pct"] for r in rows) / len(rows)
    print("-" * 70)
    print(f"{'AVERAGE':<40} {avg_acc:>8.1f}% {avg_f1:>8.1f}%")


if __name__ == "__main__":
    run_kg_experiment()
