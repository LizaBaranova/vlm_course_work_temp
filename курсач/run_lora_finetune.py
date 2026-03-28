"""
LoRA fine-tuning of Qwen2.5-VL-3B-Instruct on the ABO training set.

Training data: 100 items × up to 10 properties = up to 1000 (image, question, answer) pairs.
LoRA targets: q_proj and v_proj attention layers.
Optimizer: AdamW with cosine LR schedule.
Hardware: Apple MPS (float16).

Checkpoint is saved to курсач/lora_checkpoint/
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    MODEL_LORA,
    LORA_CHECKPOINT_DIR,
    LORA_CONFIG,
    TRAIN_CONFIG,
    TARGET_PROPERTIES,
    PROPERTY_VALUES,
)
from dataset_utils import build_dataset_split
from prompts import build_lora_question


# ─── Build instruction dataset ───────────────────────────────────────────────

def build_train_dataset(processor):
    """
    Return list of encoded chat conversations.
    Each sample: one (image, question, answer) pair.
    """
    from PIL import Image

    train_items = build_dataset_split("train")
    samples = []

    for item in train_items:
        image_path = item["image_path"]
        if not os.path.exists(image_path):
            continue
        image = Image.open(image_path).convert("RGB")

        for group, prop, vtype in TARGET_PROPERTIES:
            prop_key = f"{group}.{prop}"
            gt = item["properties"].get(prop_key)
            if gt is None:
                continue

            question = build_lora_question(prop_key)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text",  "text": question},
                    ],
                },
                {
                    "role": "assistant",
                    "content": gt,
                },
            ]
            samples.append((image, messages))

    print(f"Training pairs: {len(samples)}")
    return samples


class AboDataset(torch.utils.data.Dataset):
    def __init__(self, samples, processor, max_len: int = 512):
        self.samples = samples
        self.processor = processor
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, messages = self.samples[idx]

        # Encode the full conversation (including assistant answer)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        # Encode the prompt-only part (to compute the labels mask)
        prompt_messages = messages[:-1]  # user turn only
        prompt_text = self.processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )

        encoding = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
        )
        prompt_encoding = self.processor(
            text=[prompt_text],
            images=[image],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        pixel_values = encoding.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.squeeze(0)

        # Labels: -100 for prompt tokens, actual ids for answer tokens
        prompt_len = prompt_encoding["attention_mask"].sum().item()
        labels = input_ids.clone()
        labels[:prompt_len] = -100
        # Mask padding
        labels[attention_mask == 0] = -100

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if pixel_values is not None:
            result["pixel_values"] = pixel_values

        # image_grid_thw is needed by Qwen2.5-VL
        if "image_grid_thw" in encoding:
            result["image_grid_thw"] = encoding["image_grid_thw"].squeeze(0)

        return result


def collate_fn(batch):
    """Simple collator – stack all tensors."""
    keys = batch[0].keys()
    result = {}
    for k in keys:
        tensors = [b[k] for b in batch]
        try:
            result[k] = torch.stack(tensors)
        except Exception:
            result[k] = tensors
    return result


# ─── Fine-tuning loop ─────────────────────────────────────────────────────────

def run_lora_finetune():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, TaskType

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Fine-tuning on device: {device}")

    # Load base model
    print(f"Loading base model: {MODEL_LORA}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_LORA,
        torch_dtype=torch.float16,
        device_map={"": device},
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL_LORA, trust_remote_code=True)

    # Apply LoRA
    lora_cfg = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        target_modules=LORA_CONFIG["target_modules"],
        bias=LORA_CONFIG["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Dataset
    samples = build_train_dataset(processor)
    dataset = AboDataset(
        samples, processor, max_len=TRAIN_CONFIG["max_seq_len"]
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAIN_CONFIG["learning_rate"]
    )
    total_steps = (
        len(dataloader)
        // TRAIN_CONFIG["gradient_accumulation_steps"]
        * TRAIN_CONFIG["num_epochs"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1)
    )

    # Training loop
    model.train()
    grad_accum = TRAIN_CONFIG["gradient_accumulation_steps"]

    for epoch in range(TRAIN_CONFIG["num_epochs"]):
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

            if "pixel_values" in batch:
                pv = batch["pixel_values"]
                if isinstance(pv, torch.Tensor):
                    kwargs["pixel_values"] = pv.to(device)

            if "image_grid_thw" in batch:
                thw = batch["image_grid_thw"]
                if isinstance(thw, torch.Tensor):
                    kwargs["image_grid_thw"] = thw.to(device)

            outputs = model(**kwargs)
            loss = outputs.loss / grad_accum
            loss.backward()
            total_loss += loss.item() * grad_accum

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{TRAIN_CONFIG['num_epochs']} — loss: {avg_loss:.4f}")

    # Save LoRA checkpoint
    os.makedirs(LORA_CHECKPOINT_DIR, exist_ok=True)
    model.save_pretrained(LORA_CHECKPOINT_DIR)
    processor.save_pretrained(LORA_CHECKPOINT_DIR)
    print(f"LoRA checkpoint saved → {LORA_CHECKPOINT_DIR}")


if __name__ == "__main__":
    run_lora_finetune()
