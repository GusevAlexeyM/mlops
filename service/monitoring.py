from collections import Counter
from math import ceil


DISTRIBUTION_LABELS = {
    "area": ("< 40 м²", "40–< 60 м²", "60–< 80 м²", "≥ 80 м²"),
    "rooms": ("1 комната", "2 комнаты", "3 комнаты", "Другие"),
}
REFERENCE_ARTIFACT = "monitoring/feature_distribution.json"


def feature_distribution(rows):
    area_counts = Counter()
    room_counts = Counter()
    for row in rows:
        area_counts[sum(row["total_meters"] >= boundary for boundary in (40, 60, 80))] += 1
        room_group = next((idx for idx in range(3) if row[f"rooms_{idx + 1}"]), 3)
        room_counts[room_group] += 1

    return {
        "count": sum(area_counts.values()),
        "area": [area_counts[idx] for idx in range(4)],
        "rooms": [room_counts[idx] for idx in range(4)],
    }


def compare_distributions(reference, observed):
    if not reference or not reference["count"] or not observed["count"]:
        return []

    comparison = []
    for feature, labels in DISTRIBUTION_LABELS.items():
        shares = [
            (label, 100 * ref / reference["count"], 100 * current / observed["count"])
            for label, ref, current in zip(labels, reference[feature], observed[feature], strict=True)
        ]
        difference = sum(abs(ref - current) for _, ref, current in shares) / 2
        title = {"area": "Площадь", "rooms": "Число комнат"}[feature]
        comparison.append({"title": title, "shares": shares, "difference": difference})
    return comparison


def request_metrics(records):
    measured = [record for record in records if record["http_status"] is not None]
    timings = sorted(record["duration_ms"] for record in measured if record["duration_ms"] is not None)
    errors = sum(500 <= record["http_status"] < 600 for record in measured)
    return {
        "measured": len(measured),
        "p95": timings[ceil(len(timings) * 0.95) - 1] if timings else None,
        "http_5xx_pct": 100 * errors / len(measured) if measured else None,
    }
