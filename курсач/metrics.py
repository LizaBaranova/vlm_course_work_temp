"""
Compute and save evaluation metrics matching the baseline CSV format.

Columns (same as baseline experiments):
  property, group, value_type,
  pred_yes_count, pred_no_count, pred_yes_pct, coverage_pct,
  gt_known_count, extracted_when_gt_known, missed_when_gt_known,
  coverage_on_gt_known_pct,
  accuracy_pct, macro_f1_pct, selective_accuracy_pct, exact_match_on_gt_known_pct
"""
import csv
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from config import TARGET_PROPERTIES


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b > 0 else default


def _macro_f1(
    predictions: List[Optional[str]],
    ground_truths: List[Optional[str]],
    valid_values: List[str],
) -> float:
    """
    Macro-averaged F1 over valid label classes.
    Unknown / None gt entries are excluded from per-class calculations.
    """
    # Filter to items where gt is known and valid
    pairs = [
        (p, g) for p, g in zip(predictions, ground_truths)
        if g is not None and g in valid_values
    ]
    if not pairs:
        return 0.0

    f1s = []
    for cls in valid_values:
        if cls == "unknown":
            continue
        tp = sum(1 for p, g in pairs if g == cls and p == cls)
        fp = sum(1 for p, g in pairs if g != cls and p == cls)
        fn = sum(1 for p, g in pairs if g == cls and p != cls)
        prec = _safe_div(tp, tp + fp)
        rec  = _safe_div(tp, tp + fn)
        f1   = _safe_div(2 * prec * rec, prec + rec)
        f1s.append(f1)

    return sum(f1s) / len(f1s) if f1s else 0.0


def compute_property_metrics(
    predictions: List[Optional[str]],
    ground_truths: List[Optional[str]],
    valid_values: List[str],
) -> dict:
    """
    Compute all metrics for a single property.

    Args:
        predictions:  list of predicted values (None = model abstained / unknown)
        ground_truths: list of GT values (None = unknown in annotations)
        valid_values: list of allowed enum values for this property
    """
    total = len(predictions)
    assert total == len(ground_truths), "Length mismatch"

    # Coverage
    pred_yes = sum(1 for p in predictions if p is not None and p != "unknown")
    pred_no  = total - pred_yes
    pred_yes_pct = round(_safe_div(pred_yes, total) * 100, 2)
    coverage_pct = pred_yes_pct

    # GT-known subset
    gt_known_idx = [i for i, g in enumerate(ground_truths) if g is not None]
    gt_known_count = len(gt_known_idx)
    extracted_gt = sum(
        1 for i in gt_known_idx
        if predictions[i] is not None and predictions[i] != "unknown"
    )
    missed_gt = gt_known_count - extracted_gt
    cov_on_gt = round(_safe_div(extracted_gt, gt_known_count) * 100, 2)

    # Accuracy (over ALL items; unknown prediction = wrong)
    correct = sum(
        1 for p, g in zip(predictions, ground_truths)
        if p is not None and g is not None and p == g
    )
    accuracy_pct = round(_safe_div(correct, total) * 100, 2)

    # Selective accuracy (only where model gave a non-unknown answer)
    answered = [(p, g) for p, g in zip(predictions, ground_truths) if p is not None and p != "unknown"]
    sel_correct = sum(1 for p, g in answered if g is not None and p == g)
    selective_accuracy_pct = round(_safe_div(sel_correct, len(answered)) * 100, 2)

    # Exact match on gt-known items
    em_gt = sum(
        1 for i in gt_known_idx
        if predictions[i] is not None and predictions[i] == ground_truths[i]
    )
    exact_match_on_gt_known_pct = round(_safe_div(em_gt, gt_known_count) * 100, 2)

    # Macro F1
    macro_f1 = round(_macro_f1(predictions, ground_truths, valid_values) * 100, 2)

    return {
        "pred_yes_count": pred_yes,
        "pred_no_count":  pred_no,
        "pred_yes_pct":   pred_yes_pct,
        "coverage_pct":   coverage_pct,
        "gt_known_count": gt_known_count,
        "extracted_when_gt_known": extracted_gt,
        "missed_when_gt_known":    missed_gt,
        "coverage_on_gt_known_pct": cov_on_gt,
        "accuracy_pct":              accuracy_pct,
        "macro_f1_pct":              macro_f1,
        "selective_accuracy_pct":    selective_accuracy_pct,
        "exact_match_on_gt_known_pct": exact_match_on_gt_known_pct,
    }


def save_metrics_csv(
    results: List[dict],
    output_path: str,
) -> None:
    """
    Write the metrics CSV in the baseline format.

    Each entry in `results` must have keys:
        property, group, value_type, + all metric keys from compute_property_metrics()
    """
    fieldnames = [
        "property", "group", "value_type",
        "pred_yes_count", "pred_no_count", "pred_yes_pct", "coverage_pct",
        "gt_known_count", "extracted_when_gt_known", "missed_when_gt_known",
        "coverage_on_gt_known_pct",
        "accuracy_pct", "macro_f1_pct", "selective_accuracy_pct",
        "exact_match_on_gt_known_pct",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"Saved metrics → {output_path}")
