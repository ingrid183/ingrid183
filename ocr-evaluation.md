# Eight correct OCR readings, seven usable records

**Ingrid Valentina Sánchez Manzano** · Computer vision · Python · Evaluation

In a batch of 12 synthetic inventory labels, the reader returned nine strings. Depending on the denominator, the same batch looks 88.9%, 80.0% or 58.3% successful. Which number should you trust?

All three describe something different. I built this small, reproducible example to show how I investigate missing results before deciding whether to change an OCR model.

> **Scope.** This is an independent teaching example. The labels, reader outputs and validation rules are invented. The script evaluates recorded outcomes locally. It does not run an OCR engine or measure production performance.

## Follow one label through the pipeline

Consider a warehouse importing labels into a product catalog. An image must arrive, the reader must return text, and the catalog must recognize the item. We also have a human-verified reference for every label in this example.

| Reference | Reader output | Catalog outcome | What happened |
| --- | --- | --- | --- |
| BX-101 | BX-101 | Accepted | Correct record |
| BX-108 | BX-108 | Rejected | The catalog is missing this item |
| BX-109 | BX-106 | Accepted | A valid code points to the wrong item |
| BX-110 | Empty | No submission | The reader abstained |
| BX-111 | No image | No submission | The reader never ran |

The most expensive mistake may be the quiet one. A valid code can pass a catalog check and still attach the wrong item to an order. That is why I compare against a reference, even for accepted records.

## Reproduce the calculation

Save the following block as `evaluate.py` and run `python evaluate.py` with Python 3.9 or later. It uses only the standard library.

```python
"""Evaluate a fixed synthetic inventory batch. No network or external data."""

from collections import Counter

catalog = {f"BX-{i}" for i in range(101, 108)}
# Seven correct, accepted records. Each tuple is (reference, reader output).
batch = [(code, code) for code in sorted(catalog)]
batch += [
    ("BX-108", "BX-108"),  # correct but absent from the catalog
    ("BX-109", "BX-106"),  # wrong but present in the catalog
    ("BX-110", ""),        # reader ran but returned no text
    ("BX-111", None),      # image unavailable
    ("BX-112", None),      # image unavailable
]


def classify(reference, output):
    if output is None:
        return "missing_image"
    if not output:
        return "abstained"
    if output != reference:
        return "false_accept" if output in catalog else "wrong_rejected"
    return "usable" if output in catalog else "catalog_miss"


counts = Counter(classify(*row) for row in batch)
total = len(batch)
available = total - counts["missing_image"]
returned = available - counts["abstained"]
correct = counts["usable"] + counts["catalog_miss"]
accepted = counts["usable"] + counts["false_accept"]

assert (total, available, returned, correct, accepted) == (12, 10, 9, 8, 8)
assert counts["false_accept"] == 1

for label, n, d in [
    ("Exact match among readings", correct, returned),
    ("Exact match among images", correct, available),
    ("Usable records", counts["usable"], total),
    ("Wrong among accepted", counts["false_accept"], accepted),
]:
    print(f"{label}: {n}/{d} ({n / d:.1%})")
```

## Expected output

```text
Exact match among readings: 8/9 (88.9%)
Exact match among images: 8/10 (80.0%)
Usable records: 7/12 (58.3%)
Wrong among accepted: 1/8 (12.5%)
```

## What I would investigate first

1. **Check the accepted error.** I would inspect the original label and confirm the reference. A silent mismatch deserves attention because no rejection alerted the operator.
2. **Trace the two missing images.** An OCR upgrade cannot recover a file that never reached the reader. I would check input availability separately.
3. **Reconcile the catalog.** BX-108 was read correctly. I would check whether it belongs in the catalog before treating the rejection as an OCR problem.
4. **Evaluate the abstention.** I would review the empty reading alongside a larger sample of comparable labels before changing the reader.

For a real evaluation, I would keep a held-out labeled dataset, report sample sizes and compare the same inputs across versions. I would time image acquisition, inference and validation separately, then report end-to-end latency including timeouts. This small fixture tests the counting logic only.

[Back to my GitHub profile](https://github.com/ingrid183)
