import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.classifier.classifier_pipeline import classify_document  # noqa: E402
from services.classifier.l1_regex import classify_l1  # noqa: E402
from services.classifier.l2_finbert import classify_l2  # noqa: E402


VALID_LABELS = [
    "GST_INVOICE",
    "PURCHASE_BILL",
    "EXPENSE_RECEIPT",
    "UTILITY_BILL",
    "CREDIT_NOTE",
    "DEBIT_NOTE",
]


def load_examples(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("examples", [])
        if not isinstance(payload, list):
            raise ValueError("JSON input must be a list or an object with an 'examples' list")
        return payload

    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    raise ValueError("Unsupported file format. Use .json, .jsonl, or .csv")


def normalize_examples(raw_examples: list[dict]) -> list[dict]:
    examples = []
    for index, row in enumerate(raw_examples, start=1):
        text = str(
            row.get("text")
            or row.get("ocr_text")
            or row.get("full_text")
            or ""
        ).strip()
        label = str(
            row.get("label")
            or row.get("doc_type")
            or row.get("ground_truth")
            or ""
        ).strip().upper()

        if not text or not label:
            raise ValueError(f"Row {index} is missing text or label")
        if label not in VALID_LABELS:
            raise ValueError(f"Row {index} has unsupported label: {label}")

        examples.append({"text": text, "label": label})
    return examples


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def build_confusion_matrix(labels: list[str], golds: list[str], preds: list[str]) -> dict[str, dict[str, int]]:
    matrix = {gold: {pred: 0 for pred in labels} for gold in labels}
    for gold, pred in zip(golds, preds):
        matrix[gold][pred] += 1
    return matrix


def classification_metrics(labels: list[str], golds: list[str], preds: list[str]) -> dict:
    confusion = build_confusion_matrix(labels, golds, preds)
    total = len(golds)
    correct = sum(1 for gold, pred in zip(golds, preds) if gold == pred)

    per_class = {}
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        support = sum(confusion[label].values())

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support

    class_count = len(labels)
    return {
        "accuracy": round(safe_div(correct, total), 4),
        "macro_precision": round(macro_precision / class_count, 4),
        "macro_recall": round(macro_recall / class_count, 4),
        "macro_f1": round(macro_f1 / class_count, 4),
        "weighted_precision": round(safe_div(weighted_precision, total), 4),
        "weighted_recall": round(safe_div(weighted_recall, total), 4),
        "weighted_f1": round(safe_div(weighted_f1, total), 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def evaluate_classifier(examples: list[dict]) -> dict:
    golds = []
    hybrid_preds = []
    l1_preds = []
    l2_preds = []
    routes = Counter()
    l1_attempted = 0
    l1_exact = 0
    l2_exact = 0
    low_confidence_cases = 0

    for row in examples:
        text = row["text"]
        gold = row["label"]

        l1_type, l1_conf = classify_l1(text)
        l2_type, l2_conf, _ = classify_l2(text)
        hybrid = classify_document(text)

        golds.append(gold)
        hybrid_preds.append(hybrid["type"])
        l1_preds.append(l1_type if l1_type else "NONE")
        l2_preds.append(l2_type)
        routes[hybrid["classifier_level"]] += 1

        if l1_type:
            l1_attempted += 1
            if l1_type == gold:
                l1_exact += 1

        if l2_type == gold:
            l2_exact += 1

        if hybrid["classifier_level"] == "L3":
            low_confidence_cases += 1

    result = {
        "total_examples": len(examples),
        "route_distribution": dict(routes),
        "route_share": {
            key: round(safe_div(value, len(examples)), 4)
            for key, value in routes.items()
        },
        "l1_rule_match_rate": round(safe_div(l1_attempted, len(examples)), 4),
        "l1_accuracy_when_matched": round(safe_div(l1_exact, l1_attempted), 4),
        "l2_top1_accuracy": round(safe_div(l2_exact, len(examples)), 4),
        "hybrid_low_confidence_rate": round(safe_div(low_confidence_cases, len(examples)), 4),
        "hybrid_metrics": classification_metrics(VALID_LABELS, golds, hybrid_preds),
        "l2_metrics": classification_metrics(VALID_LABELS, golds, l2_preds),
    }

    return result


def print_summary(result: dict) -> None:
    print("\nHYBRID CLASSIFIER METRICS")
    print("=" * 32)
    print(f"Total examples            : {result['total_examples']}")
    print(f"L1 rule match rate        : {result['l1_rule_match_rate']:.4f}")
    print(f"L1 accuracy when matched  : {result['l1_accuracy_when_matched']:.4f}")
    print(f"L2 top-1 accuracy         : {result['l2_top1_accuracy']:.4f}")
    print(f"Low-confidence L3 rate    : {result['hybrid_low_confidence_rate']:.4f}")

    print("\nRouting distribution")
    print("-" * 20)
    for key, value in sorted(result["route_distribution"].items()):
        share = result["route_share"].get(key, 0.0)
        print(f"{key:>2}: {value} ({share * 100:.2f}%)")

    hybrid = result["hybrid_metrics"]
    print("\nFinal hybrid metrics")
    print("-" * 20)
    print(f"Accuracy         : {hybrid['accuracy']:.4f}")
    print(f"Macro Precision  : {hybrid['macro_precision']:.4f}")
    print(f"Macro Recall     : {hybrid['macro_recall']:.4f}")
    print(f"Macro F1         : {hybrid['macro_f1']:.4f}")
    print(f"Weighted F1      : {hybrid['weighted_f1']:.4f}")

    print("\nPer-class hybrid metrics")
    print("-" * 24)
    for label, metrics in hybrid["per_class"].items():
        print(
            f"{label:16s} "
            f"P={metrics['precision']:.4f} "
            f"R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"support={metrics['support']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hybrid document classifier on a labeled dataset."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Labeled dataset file (.json, .jsonl, or .csv) with text + label columns.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to save all computed metrics as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_examples = load_examples(args.input_path.resolve())
    examples = normalize_examples(raw_examples)
    result = evaluate_classifier(examples)
    print_summary(result)

    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved metrics JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
