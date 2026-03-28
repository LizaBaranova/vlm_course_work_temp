"""Central configuration for all experiments."""
import os

# ─── Paths ───────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_ROOT = os.path.join(REPO_ROOT, "dataset", "abo_150_expanded")

ANNOTATIONS_PATH = os.path.join(DATASET_ROOT, "selected_150_annotations.jsonl")
PHOTOS_DIR = os.path.join(DATASET_ROOT, "selected_150_photos", "panels")
YAML_PATH = os.path.join(DATASET_ROOT, "physics_properties.yaml")

VAL_IDS_PATH = os.path.join(DATASET_ROOT, "splits", "seed42_val50_train100", "val_ids.txt")
TRAIN_IDS_PATH = os.path.join(DATASET_ROOT, "splits", "seed42_val50_train100", "train_ids.txt")

RESULTS_DIR = os.path.join(REPO_ROOT, "expirements")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Models ──────────────────────────────────────────────────────────────────
MODEL_KG   = "Qwen/Qwen2.5-VL-3B-Instruct"   # used for KG-enhanced prompting
MODEL_LORA = "Qwen/Qwen2.5-VL-3B-Instruct"   # base for LoRA fine-tuning

LORA_CHECKPOINT_DIR = os.path.join(REPO_ROOT, "курсач", "lora_checkpoint")

# ─── Target properties ───────────────────────────────────────────────────────
# Same 10 properties as in the baseline experiments
TARGET_PROPERTIES = [
    ("intrinsic", "main_material",        "categorical"),
    ("intrinsic", "transparency_class",   "categorical"),
    ("intrinsic", "glossiness_class",     "categorical"),
    ("intrinsic", "surface_roughness_class", "categorical"),
    ("intrinsic", "shape_class",          "categorical"),
    ("intrinsic", "rigidity_class",       "categorical"),
    ("intrinsic", "friction_class",       "categorical"),
    ("intrinsic", "metallic_appearance",  "boolean"),
    ("intrinsic", "state_of_matter",      "categorical"),
    ("affordance", "breakable",           "boolean"),
]

# ─── Valid values per property ───────────────────────────────────────────────
PROPERTY_VALUES = {
    "intrinsic.main_material": [
        "wood", "metal", "glass", "ceramic", "stone", "plastic", "fabric",
        "rubber", "paper", "cardboard", "leather", "food", "liquid", "foam",
        "sponge", "wax", "organic", "composite", "unknown",
    ],
    "intrinsic.transparency_class": ["opaque", "translucent", "transparent", "unknown"],
    "intrinsic.glossiness_class":   ["matte", "semi_glossy", "glossy", "mirror_like", "unknown"],
    "intrinsic.surface_roughness_class": ["very_smooth", "smooth", "medium", "rough", "very_rough", "unknown"],
    "intrinsic.shape_class": [
        "flat_plate", "box_like", "cylinder", "sphere", "cone", "torus",
        "elongated_rod", "bowl_like", "irregular", "other", "unknown",
    ],
    "intrinsic.rigidity_class":   ["floppy", "flexible", "semi_rigid", "rigid", "unknown"],
    "intrinsic.friction_class":   ["slippery", "normal", "high", "sticky", "unknown"],
    "intrinsic.metallic_appearance": ["true", "false"],
    "intrinsic.state_of_matter": [
        "solid", "liquid", "gas", "granular", "powder", "gel", "foam", "unknown",
    ],
    "affordance.breakable": ["true", "false"],
}

# ─── LoRA hyperparameters ─────────────────────────────────────────────────────
LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

TRAIN_CONFIG = {
    "num_epochs": 3,
    "batch_size": 1,
    "learning_rate": 2e-4,
    "max_seq_len": 512,
    "gradient_accumulation_steps": 4,
}
