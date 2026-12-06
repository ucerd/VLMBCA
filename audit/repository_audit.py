"""Reproduce the revision's filename audit and oracle-medium-only baseline."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PATTERN = re.compile(r"^([^()]+)\(([^()]+)\)_?\d+\.(?:png|jpg|jpeg)$", re.I)

def parse(filename):
    match = PATTERN.fullmatch(filename)
    if not match:
        raise ValueError(f"Unrecognized filename: {filename}")
    species, medium = match.groups()
    return species, medium.lower()

def validate(row):
    c = row["conversations"]
    return (len(c) == 2 and [t.get("from") for t in c] == ["human", "gpt"]
            and all(isinstance(t.get("value"), str) and t["value"].strip() for t in c))

def audit(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    filenames = [r["image"] for r in rows]
    ids = [r["id"] for r in rows]
    assert all(isinstance(x, int) for x in ids) and len(set(ids)) == len(ids)
    invalid = [r["id"] for r in rows if not validate(r)]
    classes = defaultdict(list)
    for name in sorted(set(filenames)):
        classes[parse(name)].append(name)
    labels = sorted(classes)
    index = {label: i for i, label in enumerate(labels)}
    perm = np.random.default_rng(SEED).permutation(len(rows))
    n_test = math.ceil(.15 * len(rows))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    train_names = {filenames[i] for i in train_idx}
    test_names = {filenames[i] for i in test_idx}
    overlap = train_names & test_names
    train, test = {}, {}
    for label in labels:
        names = sorted(classes[label])
        perm = np.random.default_rng(SEED).permutation(len(names))
        n = round(.15 * len(names))
        for i in perm[:n]:
            test[names[i]] = label
        for i in perm[n:]:
            train[names[i]] = label
    assert not set(train) & set(test)
    by_medium = defaultdict(Counter)
    for label in train.values():
        by_medium[label[1]][label] += 1
    majority = {m: min(counts, key=lambda label: (-counts[label], label))
                for m, counts in by_medium.items()}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    predictions = []
    for name, label in sorted(test.items()):
        pred = majority[label[1]]
        cm[index[label], index[pred]] += 1
        predictions.append({"filename": name, "true_class": list(label),
                            "predicted_class": list(pred), "medium": label[1]})
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support != 0)
    f1 = np.divide(2*tp, support+predicted, out=np.zeros(len(labels)), where=(support+predicted)!=0)
    return {
        "scope": "Raw-annotation metadata audit; not historical split reconstruction, not VLM inference, not independent-plate validation.",
        "seed": SEED, "numpy_version": np.__version__,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "records": len(rows), "unique_ids": len(set(ids)), "unique_filenames": len(set(filenames)),
        "classes": len(labels), "invalid_format_ids": invalid, "conforming_records": len(rows)-len(invalid),
        "illustrative_row_split": {"train_records": len(train_idx), "test_records": len(test_idx),
           "train_filenames": len(train_names), "test_filenames": len(test_names),
           "overlapping_test_filenames": len(overlap),
           "test_records_with_seen_filename": sum(filenames[i] in train_names for i in test_idx)},
        "filename_disjoint_metadata_control": {"train_filenames": len(train), "test_filenames": len(test),
           "overlap": len(set(train)&set(test)), "class_order": [list(l) for l in labels],
           "training_partition": [{"filename": k, "class": list(v)} for k,v in sorted(train.items())],
           "predictions": predictions, "confusion_matrix": cm.tolist(),
           "correct": int(tp.sum()), "accuracy": float(tp.sum()/cm.sum()),
           "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean())}
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT/"annotations/conversations.jsonl")
    p.add_argument("--output", type=Path, default=ROOT/"audit/audit_results.json")
    args = p.parse_args()
    result = audit(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="filename_disjoint_metadata_control"},indent=2))
    b=result["filename_disjoint_metadata_control"]
    print(f"Medium-only: {b['correct']}/{b['test_filenames']}; accuracy={100*b['accuracy']:.2f}%; balanced accuracy={100*b['balanced_accuracy']:.2f}%; macro-F1={100*b['macro_f1']:.2f}%")

if __name__ == "__main__":
    main()
