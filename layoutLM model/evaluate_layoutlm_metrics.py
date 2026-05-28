import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

try:
    from seqeval.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: seqeval. Install it with `pip install seqeval` and rerun."
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_SYNTHETIC_MODEL = SCRIPT_DIR / "layoutlm-synthetic-trained"
DEFAULT_SYNTHETIC_DATASET = SCRIPT_DIR / "Synthetic_Test_Data"
DEFAULT_SROIE_MODEL = SCRIPT_DIR / "layoutlm-sroie-trained"
DEFAULT_SROIE_DATASET = SCRIPT_DIR / "SROIE2019" / "test"

SYNTHETIC_TARGET_FIELDS = [
    "INVOICE_NO",
    "INVOICE_DATE",
    "VENDOR_NAME",
    "VENDOR_GSTIN",
    "VENDOR_ADDRESS",
    "BUYER_NAME",
    "BUYER_GSTIN",
    "BUYER_ADDRESS",
    "TAXABLE_AMOUNT",
    "CGST_AMOUNT",
    "SGST_AMOUNT",
    "IGST_AMOUNT",
    "TOTAL_AMOUNT",
    "DUE_DATE",
    "PO_NUMBER",
    "SUBTOTAL",
    "PAYMENT_TERMS",
]

SROIE_TARGET_FIELDS = [
    "VENDOR_NAME",
    "INVOICE_DATE",
    "TOTAL_AMOUNT",
]


def normalize_box_1000(box: list[int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1 = int(1000 * x1 / width)
    y1 = int(1000 * y1 / height)
    x2 = int(1000 * x2 / width)
    y2 = int(1000 * y2 / height)

    x1 = max(0, min(1000, x1))
    y1 = max(0, min(1000, y1))
    x2 = max(0, min(1000, x2))
    y2 = max(0, min(1000, y2))

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    return [x1, y1, x2, y2]


def normalize_text(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(",:;*()[]{}<>")


def tokenize_text(text: str) -> list[str]:
    return [token for token in str(text).split() if token.strip()]


def split_line_into_token_boxes(text: str, line_box: list[int]) -> tuple[list[str], list[list[int]]]:
    tokens = tokenize_text(text)
    if not tokens:
        return [], []

    if len(tokens) == 1:
        return tokens, [line_box]

    x1, y1, x2, y2 = line_box
    if x2 <= x1:
        return tokens, [line_box] * len(tokens)

    char_lengths = [max(len(token), 1) for token in tokens]
    total_chars = sum(char_lengths)

    token_boxes: list[list[int]] = []
    current_x = x1
    used_chars = 0

    for index, token_length in enumerate(char_lengths):
        if index == len(tokens) - 1:
            next_x = x2
        else:
            used_chars += token_length
            next_x = x1 + round((x2 - x1) * used_chars / total_chars)

        token_boxes.append([current_x, y1, max(current_x, next_x), y2])
        current_x = next_x

    return tokens, token_boxes


def clean_token(token: str) -> str:
    return normalize_text(token)


def load_labels_from_model(model_dir: Path) -> list[str]:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in model directory: {model_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    id2label = config.get("id2label", {})
    labels = [label for _, label in sorted(((int(idx), label) for idx, label in id2label.items()), key=lambda item: item[0])]
    if not labels:
        raise ValueError(f"No id2label mapping found in {config_path}")
    return labels


def get_word_level_predictions(words: list[str], encoding, pred_ids: list[int], id2label: dict[int, str]) -> list[str]:
    word_ids = encoding.word_ids(batch_index=0)
    word_pred_ids: list[int | None] = [None] * len(words)

    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if 0 <= word_idx < len(words) and word_pred_ids[word_idx] is None:
            word_pred_ids[word_idx] = int(pred_ids[token_idx])

    word_labels = []
    for word_idx in range(len(words)):
        pred_id = word_pred_ids[word_idx]
        word_labels.append("O" if pred_id is None else id2label[pred_id])
    return word_labels


def extract_fields_from_bio_labels(words: list[str], label_names: list[str], target_fields: list[str]) -> dict[str, str]:
    results = {field: [] for field in target_fields}
    current_field = None

    for word, label in zip(words, label_names):
        if label == "O":
            current_field = None
            continue

        if label.startswith("B-"):
            current_field = label[2:]
            if current_field in results:
                results[current_field].append(word)
            else:
                current_field = None
        elif label.startswith("I-"):
            field = label[2:]
            if current_field == field and field in results:
                results[field].append(word)
            else:
                current_field = None
        else:
            current_field = None

    return {field: normalize_text(" ".join(tokens)) for field, tokens in results.items()}


def compute_common_metrics(
    true_labels: list[list[str]],
    pred_labels: list[list[str]],
) -> dict:
    return {
        "token_accuracy": round(float(accuracy_score(true_labels, pred_labels)), 4),
        "precision": round(float(precision_score(true_labels, pred_labels)), 4),
        "recall": round(float(recall_score(true_labels, pred_labels)), 4),
        "f1": round(float(f1_score(true_labels, pred_labels)), 4),
        "classification_report": classification_report(true_labels, pred_labels, digits=4, output_dict=True),
    }


def print_common_metrics(metrics: dict) -> None:
    print("\nTOKEN-LEVEL METRICS")
    print("=" * 30)
    print(f"Token accuracy : {metrics['token_accuracy']:.4f}")
    print(f"Precision      : {metrics['precision']:.4f}")
    print(f"Recall         : {metrics['recall']:.4f}")
    print(f"F1             : {metrics['f1']:.4f}")


def find_exact_spans(words: list[str], entity_tokens: list[str]) -> list[tuple[int, int]]:
    spans = []
    count = len(entity_tokens)
    if count == 0 or count > len(words):
        return spans

    for index in range(len(words) - count + 1):
        if words[index:index + count] == entity_tokens:
            spans.append((index, index + count - 1))
    return spans


def pick_best_total_span(words: list[str], boxes: list[list[int]], spans: list[tuple[int, int]]) -> tuple[int, int] | None:
    keywords = {"total", "grand", "amount", "due", "payable", "inclusive", "incl", "net", "balance"}

    best_span = None
    best_score = -1e9

    for start, end in spans:
        _, _, x2, y2 = boxes[start]
        nearby_words = words[max(0, start - 6):min(len(words), end + 7)]

        score = 0.0
        for word in nearby_words:
            if word in keywords:
                score += 8.0

        score += y2 / 100.0
        score += x2 / 200.0
        score += start / max(1, len(words))

        if score > best_score:
            best_score = score
            best_span = (start, end)

    return best_span


def apply_bio_labels(label_names: list[str], span: tuple[int, int], entity_name: str) -> None:
    start, end = span
    for index in range(start, end + 1):
        label_names[index] = f"B-{entity_name}" if index == start else f"I-{entity_name}"


def build_sroie_word_labels(words: list[str], boxes: list[list[int]], entity_payload: dict) -> list[str]:
    clean_words = [clean_token(word) for word in words]
    label_names = ["O"] * len(words)

    mapping = [
        ("company", "VENDOR_NAME"),
        ("date", "INVOICE_DATE"),
        ("total", "TOTAL_AMOUNT"),
    ]

    for entity_key, label_name in mapping:
        entity_text = entity_payload.get(entity_key, "")
        entity_tokens = [clean_token(token) for token in tokenize_text(entity_text) if clean_token(token)]
        if not entity_tokens:
            continue

        spans = find_exact_spans(clean_words, entity_tokens)
        if not spans:
            continue

        chosen_span = pick_best_total_span(clean_words, boxes, spans) if label_name == "TOTAL_AMOUNT" else spans[0]
        if chosen_span is not None:
            apply_bio_labels(label_names, chosen_span, label_name)

    return label_names


def evaluate_synthetic(model_dir: Path, dataset_root: Path, device: torch.device) -> dict:
    image_dir = dataset_root / "images"
    token_dir = dataset_root / "tokens"
    annotation_dir = dataset_root / "annotations"

    for required_dir in [image_dir, token_dir, annotation_dir]:
        if not required_dir.exists():
            raise FileNotFoundError(f"Missing required dataset folder: {required_dir}")

    labels = load_labels_from_model(model_dir)
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}

    processor = LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    token_files = sorted(token_dir.glob("*.json"))
    if not token_files:
        raise FileNotFoundError(f"No token files found in {token_dir}")

    all_true_labels: list[list[str]] = []
    all_pred_labels: list[list[str]] = []
    field_correct = {field: 0 for field in SYNTHETIC_TARGET_FIELDS}
    full_doc_correct = 0
    tested_docs = 0
    skipped_docs = 0

    for token_path in token_files:
        stem = token_path.stem
        image_path = image_dir / f"{stem}.png"
        if not image_path.exists():
            image_path = image_dir / f"{stem}.jpg"
        annotation_path = annotation_dir / f"{stem}.json"

        if not image_path.exists() or not annotation_path.exists():
            skipped_docs += 1
            continue

        try:
            token_data = json.loads(token_path.read_text(encoding="utf-8"))
            annotation_data = json.loads(annotation_path.read_text(encoding="utf-8"))

            image = Image.open(image_path).convert("RGB")
            width, height = image.size
            words = token_data["words"]
            boxes = token_data["boxes"]

            norm_boxes = [normalize_box_1000(box, width, height) for box in boxes]

            true_labels = ["O"] * len(words)
            used = [False] * len(words)
            for field in annotation_data.get("fields", []):
                for token in field.get("tokens", []):
                    text = token.get("text", "").strip()
                    label = token.get("label", "O").strip()
                    if not text or label not in label2id:
                        continue
                    for index, word in enumerate(words):
                        if not used[index] and word == text:
                            true_labels[index] = label
                            used[index] = True
                            break

            encoding = processor(
                image,
                words,
                boxes=norm_boxes,
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(device) for key, value in encoding.items()}

            with torch.no_grad():
                outputs = model(**model_inputs)

            pred_ids = outputs.logits.argmax(-1).squeeze(0).cpu().tolist()
            pred_labels = get_word_level_predictions(words, encoding, pred_ids, id2label)

            all_true_labels.append(true_labels)
            all_pred_labels.append(pred_labels)

            gt_fields = {field: "" for field in SYNTHETIC_TARGET_FIELDS}
            for field in annotation_data.get("fields", []):
                label = field.get("label", "").strip()
                if label in gt_fields and not gt_fields[label]:
                    gt_fields[label] = normalize_text(field.get("text", ""))

            pred_fields = extract_fields_from_bio_labels(words, pred_labels, SYNTHETIC_TARGET_FIELDS)

            doc_ok = True
            for field in SYNTHETIC_TARGET_FIELDS:
                if pred_fields[field] == gt_fields[field]:
                    field_correct[field] += 1
                else:
                    doc_ok = False

            if doc_ok:
                full_doc_correct += 1

            tested_docs += 1
        except Exception:
            skipped_docs += 1

    if tested_docs == 0:
        raise RuntimeError("No synthetic documents could be evaluated")

    metrics = compute_common_metrics(all_true_labels, all_pred_labels)
    field_exact_accuracy = {
        field: round(field_correct[field] / tested_docs, 4)
        for field in SYNTHETIC_TARGET_FIELDS
    }
    full_document_exact_match = round(full_doc_correct / tested_docs, 4)

    return {
        "mode": "synthetic",
        "model_dir": str(model_dir),
        "dataset_root": str(dataset_root),
        "tested_docs": tested_docs,
        "skipped_docs": skipped_docs,
        **metrics,
        "field_exact_accuracy": field_exact_accuracy,
        "full_document_exact_match": full_document_exact_match,
    }


def evaluate_sroie(model_dir: Path, dataset_root: Path, device: torch.device) -> dict:
    box_dir = dataset_root / "box"
    img_dir = dataset_root / "img"
    entity_dir = dataset_root / "entities"

    for required_dir in [box_dir, img_dir, entity_dir]:
        if not required_dir.exists():
            raise FileNotFoundError(f"Missing required dataset folder: {required_dir}")

    labels = load_labels_from_model(model_dir)
    label_set = set(labels)
    id2label = {idx: label for idx, label in enumerate(labels)}

    processor = LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    box_files = sorted(box_dir.glob("*.txt"))
    if not box_files:
        raise FileNotFoundError(f"No box files found in {box_dir}")

    all_true_labels: list[list[str]] = []
    all_pred_labels: list[list[str]] = []
    field_correct = {field: 0 for field in SROIE_TARGET_FIELDS}
    full_doc_correct = 0
    tested_docs = 0
    skipped_docs = 0

    for box_path in box_files:
        stem = box_path.stem

        image_path = None
        for suffix in [".jpg", ".jpeg", ".png"]:
            candidate = img_dir / f"{stem}{suffix}"
            if candidate.exists():
                image_path = candidate
                break

        entity_path = None
        for suffix in [".json", ".txt"]:
            candidate = entity_dir / f"{stem}{suffix}"
            if candidate.exists():
                entity_path = candidate
                break

        if image_path is None or entity_path is None:
            skipped_docs += 1
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size

            words: list[str] = []
            boxes: list[list[int]] = []
            for raw_line in box_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue

                parts = line.split(",", 8)
                if len(parts) < 9:
                    continue

                coords = list(map(int, parts[:8]))
                text = parts[8].strip()
                if not text:
                    continue

                xs = coords[0::2]
                ys = coords[1::2]
                line_box = [min(xs), min(ys), max(xs), max(ys)]

                line_tokens, line_boxes = split_line_into_token_boxes(text, line_box)
                for token, token_box in zip(line_tokens, line_boxes):
                    words.append(token)
                    boxes.append(normalize_box_1000(token_box, width, height))

            if not words:
                skipped_docs += 1
                continue

            entity_payload = json.loads(entity_path.read_text(encoding="utf-8"))
            true_labels = build_sroie_word_labels(words, boxes, entity_payload)
            true_labels = [label if label in label_set else "O" for label in true_labels]

            encoding = processor(
                image,
                words,
                boxes=boxes,
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(device) for key, value in encoding.items()}

            with torch.no_grad():
                outputs = model(**model_inputs)

            pred_ids = outputs.logits.argmax(-1).squeeze(0).cpu().tolist()
            pred_labels = get_word_level_predictions(words, encoding, pred_ids, id2label)

            all_true_labels.append(true_labels)
            all_pred_labels.append(pred_labels)

            gt_fields = {
                "VENDOR_NAME": normalize_text(entity_payload.get("company", "")),
                "INVOICE_DATE": normalize_text(entity_payload.get("date", "")),
                "TOTAL_AMOUNT": normalize_text(entity_payload.get("total", "")),
            }
            pred_fields = extract_fields_from_bio_labels(words, pred_labels, SROIE_TARGET_FIELDS)

            doc_ok = True
            for field in SROIE_TARGET_FIELDS:
                if pred_fields[field] == gt_fields[field]:
                    field_correct[field] += 1
                else:
                    doc_ok = False

            if doc_ok:
                full_doc_correct += 1

            tested_docs += 1
        except Exception:
            skipped_docs += 1

    if tested_docs == 0:
        raise RuntimeError("No SROIE documents could be evaluated")

    metrics = compute_common_metrics(all_true_labels, all_pred_labels)
    field_exact_accuracy = {
        field: round(field_correct[field] / tested_docs, 4)
        for field in SROIE_TARGET_FIELDS
    }
    full_receipt_exact_match = round(full_doc_correct / tested_docs, 4)

    return {
        "mode": "sroie",
        "model_dir": str(model_dir),
        "dataset_root": str(dataset_root),
        "tested_docs": tested_docs,
        "skipped_docs": skipped_docs,
        **metrics,
        "field_exact_accuracy": field_exact_accuracy,
        "full_receipt_exact_match": full_receipt_exact_match,
    }


def print_result_summary(result: dict) -> None:
    print(f"\nRESULTS: {result['mode'].upper()}")
    print("=" * 40)
    print(f"Model        : {result['model_dir']}")
    print(f"Dataset      : {result['dataset_root']}")
    print(f"Tested docs  : {result['tested_docs']}")
    print(f"Skipped docs : {result['skipped_docs']}")

    print_common_metrics(result)

    print("\nFIELD-LEVEL EXACT ACCURACY")
    print("=" * 30)
    for field, value in result["field_exact_accuracy"].items():
        print(f"{field:20s}: {value:.4f} ({value * 100:.2f}%)")

    if result["mode"] == "synthetic":
        value = result["full_document_exact_match"]
        print(f"\nFULL DOCUMENT EXACT MATCH: {value:.4f} ({value * 100:.2f}%)")
    else:
        value = result["full_receipt_exact_match"]
        print(f"\nFULL RECEIPT EXACT MATCH : {value:.4f} ({value * 100:.2f}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LayoutLMv3 models and print token + field-level metrics."
    )
    parser.add_argument(
        "--mode",
        choices=["synthetic", "sroie", "all"],
        default="all",
        help="Which evaluation flow to run.",
    )
    parser.add_argument(
        "--synthetic-model",
        type=Path,
        default=DEFAULT_SYNTHETIC_MODEL,
        help="Path to the synthetic fine-tuned model directory.",
    )
    parser.add_argument(
        "--synthetic-dataset",
        type=Path,
        default=DEFAULT_SYNTHETIC_DATASET,
        help="Path to the synthetic test dataset root.",
    )
    parser.add_argument(
        "--sroie-model",
        type=Path,
        default=DEFAULT_SROIE_MODEL,
        help="Path to the SROIE fine-tuned model directory.",
    )
    parser.add_argument(
        "--sroie-dataset",
        type=Path,
        default=DEFAULT_SROIE_DATASET,
        help="Path to the SROIE test dataset root.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to save the metrics as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    results = []

    if args.mode in {"synthetic", "all"}:
        results.append(
            evaluate_synthetic(
                model_dir=args.synthetic_model.resolve(),
                dataset_root=args.synthetic_dataset.resolve(),
                device=device,
            )
        )

    if args.mode in {"sroie", "all"}:
        results.append(
            evaluate_sroie(
                model_dir=args.sroie_model.resolve(),
                dataset_root=args.sroie_dataset.resolve(),
                device=device,
            )
        )

    for result in results:
        print_result_summary(result)

    if args.output_json:
        payload = {"results": results}
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved metrics JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
