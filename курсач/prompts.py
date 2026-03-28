"""
Prompt templates and response parsing utilities.
"""
import re
from typing import List, Optional

from config import PROPERTY_VALUES

# ─── Human-readable property descriptions ────────────────────────────────────

PROPERTY_DESCRIPTIONS = {
    "intrinsic.main_material":        "the main/dominant material of this object",
    "intrinsic.transparency_class":   "the transparency of this object",
    "intrinsic.glossiness_class":     "the surface glossiness of this object",
    "intrinsic.surface_roughness_class": "the surface roughness of this object",
    "intrinsic.shape_class":          "the overall 3D shape class of this object",
    "intrinsic.rigidity_class":       "the structural rigidity of this object",
    "intrinsic.friction_class":       "the surface friction class of this object",
    "intrinsic.metallic_appearance":  "whether this object has a metallic appearance (true/false)",
    "intrinsic.state_of_matter":      "the physical state of matter of this object",
    "affordance.breakable":           "whether this object is breakable/fragile (true/false)",
}


def build_property_question(prop_key: str, few_shot_context: str = "") -> str:
    """
    Build a concise, structured question for a single property.
    Optionally include few-shot context from the knowledge graph.
    """
    values = PROPERTY_VALUES[prop_key]
    desc = PROPERTY_DESCRIPTIONS.get(prop_key, prop_key)
    values_str = ", ".join(values)

    context_block = ""
    if few_shot_context:
        context_block = f"\n\n{few_shot_context}\n"

    return (
        f"Look at this product image carefully.{context_block}\n"
        f"What is {desc}?\n"
        f"Choose EXACTLY ONE value from this list: [{values_str}]\n"
        f"Reply with just the single value, nothing else."
    )


def build_lora_question(prop_key: str) -> str:
    """Simplified question for LoRA fine-tuning (no context)."""
    return build_property_question(prop_key, few_shot_context="")


def parse_response(response: str, prop_key: str) -> Optional[str]:
    """
    Extract a valid enum value from the model's raw response string.
    Returns None if no valid value can be found.
    """
    valid = PROPERTY_VALUES.get(prop_key, [])
    if not valid:
        return None

    # Normalise
    resp = response.strip().lower()

    # 1. Exact match
    if resp in valid:
        return resp

    # 2. Check if any valid value appears as a word in the response
    # (longest match first to prefer "very_smooth" over "smooth")
    sorted_valid = sorted(valid, key=len, reverse=True)
    for v in sorted_valid:
        # Match whole-word / underscore-delimited token
        pattern = r"(?<![a-z_])" + re.escape(v) + r"(?![a-z_])"
        if re.search(pattern, resp):
            return v

    # 3. Boolean aliases
    if prop_key in ("intrinsic.metallic_appearance", "affordance.breakable"):
        if re.search(r"\b(yes|true|1)\b", resp):
            return "true"
        if re.search(r"\b(no|false|0)\b", resp):
            return "false"

    return None
