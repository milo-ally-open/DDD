import csv
import json
import math
import os
from pathlib import Path, PurePosixPath

import numpy as np


REFERENCE_FIELDS = {
    "kss", "kssscore", "ksslevel", "sleepinessscore", "sleepinesslevel",
    "fatiguescore", "fatiguelevel", "drowsinessscore", "drowsinesslevel",
    "alertnessscore", "perclos", "eeg", "ecg", "hrv", "heartrate", "gsr",
    "eda", "pvt", "reactiontime",
}
JOIN_FIELDS = {
    "sampleid", "imagepath", "image", "filename", "filepath", "imageid",
    "frameid", "timestamp", "frametimestamp",
}
GENERATED_REFERENCE_FILES = {
    "face_annotations.jsonl", "fi_config.json", "fatigue-index-by-image.csv",
}


def as_finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def spearman_rho(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2:
        return math.nan
    rank_x = average_ranks(x)
    rank_y = average_ranks(y)
    rank_x -= rank_x.mean()
    rank_y -= rank_y.mean()
    denominator = math.sqrt(float(np.dot(rank_x, rank_x) * np.dot(rank_y, rank_y)))
    return float(np.dot(rank_x, rank_y) / denominator) if denominator else math.nan


def kendall_tau_b(x, y):
    """Compute Kendall tau-b, accounting for ties in both inputs."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 2:
        return math.nan
    order = np.argsort(x, kind="mergesort")
    x_sorted, y_sorted = x[order], y[order]
    _, y_codes = np.unique(y_sorted, return_inverse=True)
    y_count = int(y_codes.max()) + 1
    prior_y_counts = np.zeros(y_count, dtype=np.int64)
    total_y_counts = np.bincount(y_codes, minlength=y_count)
    tied_y = sum(int(count) * (int(count) - 1) // 2 for count in total_y_counts)
    concordant = discordant = tied_x = 0
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and x_sorted[stop] == x_sorted[start]:
            stop += 1
        group_y_counts = np.bincount(y_codes[start:stop], minlength=y_count)
        group_size = stop - start
        tied_x += group_size * (group_size - 1) // 2
        for code, count in enumerate(group_y_counts):
            if count:
                concordant += int(count) * int(prior_y_counts[:code].sum())
                discordant += int(count) * int(prior_y_counts[code + 1:].sum())
        prior_y_counts += group_y_counts
        start = stop
    all_pairs = n * (n - 1) // 2
    denominator = math.sqrt((all_pairs - tied_x) * (all_pairs - tied_y))
    return float((concordant - discordant) / denominator) if denominator else math.nan


def bootstrap_rank_correlations(x, y, resamples=1000, confidence=0.95, seed=42, progress=None):
    """Return Spearman/Kendall estimates and percentile-bootstrap intervals."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) != len(y):
        raise ValueError("x and y must have equal lengths.")
    if resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("resamples must be positive and confidence must be in (0, 1).")
    rho, tau = spearman_rho(x, y), kendall_tau_b(x, y)
    if len(x) < 2:
        return rho, (math.nan, math.nan), tau, (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    rho_samples, tau_samples = [], []
    report_every = max(1, resamples // 10)
    for iteration in range(1, resamples + 1):
        indices = rng.integers(0, len(x), size=len(x))
        rho_sample = spearman_rho(x[indices], y[indices])
        tau_sample = kendall_tau_b(x[indices], y[indices])
        if math.isfinite(rho_sample):
            rho_samples.append(rho_sample)
        if math.isfinite(tau_sample):
            tau_samples.append(tau_sample)
        if progress and (iteration % report_every == 0 or iteration == resamples):
            progress(iteration, resamples)
    tail = (1.0 - confidence) / 2.0

    def interval(samples):
        if not samples:
            return math.nan, math.nan
        return tuple(float(v) for v in np.quantile(samples, [tail, 1.0 - tail]))

    return rho, interval(rho_samples), tau, interval(tau_samples)


def validate_annotations(rows, splits=("val", "test"), resamples=1000, confidence=0.95, seed=42, progress=None):
    """Report held-out class-order correlations and valid-FI coverage by class."""
    class_names = {
        str(row.get("class_name", row.get("class_id", "unknown"))) for row in rows
    }
    target_by_class = {}
    for row in rows:
        name = str(row.get("class_name", row.get("class_id", "unknown")))
        target = as_finite_number(row.get("coarse_target"))
        if target is not None:
            target_by_class[name] = target
    class_names = sorted(class_names, key=lambda name: (target_by_class.get(name, math.inf), name))
    correlation_rows, coverage_rows = [], []

    for split_index, split in enumerate(splits):
        split_rows = [row for row in rows if row.get("split") == split]
        valid_rows = [
            row for row in split_rows
            if bool(row.get("landmark_valid"))
            and as_finite_number(row.get("fi_value")) is not None
            and as_finite_number(row.get("coarse_target")) is not None
        ]
        x = np.asarray([float(row["fi_value"]) for row in valid_rows], dtype=np.float64)
        y = np.asarray([float(row["coarse_target"]) for row in valid_rows], dtype=np.float64)
        rho, rho_ci, tau, tau_ci = bootstrap_rank_correlations(
            x, y, resamples, confidence, seed + split_index,
            (lambda i, n, split=split: progress(split, i, n)) if progress else None,
        )
        correlation_rows.append({
            "split": split,
            "n": len(valid_rows),
            "spearman_rho": rho,
            "spearman_ci_low": rho_ci[0],
            "spearman_ci_high": rho_ci[1],
            "kendall_tau_b": tau,
            "kendall_ci_low": tau_ci[0],
            "kendall_ci_high": tau_ci[1],
            "confidence_level": confidence,
            "bootstrap_resamples": resamples,
        })

        for class_name in [*class_names, "ALL"]:
            class_rows = [
                row for row in split_rows
                if class_name == "ALL"
                or str(row.get("class_name", row.get("class_id", "unknown"))) == class_name
            ]
            valid_count = sum(
                bool(row.get("landmark_valid"))
                and as_finite_number(row.get("fi_value")) is not None
                for row in class_rows
            )
            coverage_rows.append({
                "split": split,
                "class": class_name,
                "annotations": len(class_rows),
                "valid_fi": valid_count,
                "coverage": valid_count / len(class_rows) if class_rows else math.nan,
            })
    return correlation_rows, coverage_rows


def _normalized_field(field):
    return "".join(character for character in str(field).casefold() if character.isalnum())


def _annotation_keys(rows):
    keys = set()
    for row in rows:
        for field in ("sample_id", "image_path"):
            value = row.get(field)
            if value is None:
                continue
            normalized = str(value).strip().replace("\\", "/").casefold()
            if normalized:
                path = PurePosixPath(normalized)
                keys.update((normalized, path.name, path.stem))
    return keys


def _read_metadata_table(path):
    suffix = path.suffix.casefold()
    if suffix in {".csv", ".tsv"}:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t" if suffix == ".tsv" else ",")
            return list(reader.fieldnames or []), list(reader)
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = next(
                (data[key] for key in ("records", "samples", "data", "annotations")
                 if isinstance(data.get(key), list)),
                [data],
            )
        else:
            records = []
    else:
        return [], []
    records = [record for record in records if isinstance(record, dict)]
    return (list(records[0].keys()) if records else []), records


def audit_independent_references(root, annotation_rows):
    """Find candidate numeric fatigue references and check sample-key alignment.

    Candidate fields still need source review to establish independence from FI.
    """
    root = Path(root)
    keys = _annotation_keys(annotation_rows)
    audits = []
    for current, directories, filenames in os.walk(root):
        directories[:] = [
            name for name in directories
            if name.casefold() not in {"images", "labels", ".git"}
        ]
        for filename in filenames:
            path = Path(current) / filename
            if path.suffix.casefold() not in {".csv", ".tsv", ".json", ".jsonl"}:
                continue
            if filename.casefold() in GENERATED_REFERENCE_FILES:
                continue
            try:
                fields, records = _read_metadata_table(path)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            ref_fields = [field for field in fields if _normalized_field(field) in REFERENCE_FIELDS]
            join_fields = [field for field in fields if _normalized_field(field) in JOIN_FIELDS]
            for field in ref_fields:
                values, matched = set(), 0
                numeric_rows = 0
                for record in records:
                    value = as_finite_number(record.get(field))
                    if value is None:
                        continue
                    numeric_rows += 1
                    values.add(value)
                    for join_field in join_fields:
                        join_value = record.get(join_field)
                        if join_value is None:
                            continue
                        normalized = str(join_value).strip().replace("\\", "/").casefold()
                        join_path = PurePosixPath(normalized)
                        if any(candidate in keys for candidate in (normalized, join_path.name, join_path.stem)):
                            matched += 1
                            break
                if numeric_rows < 2 or len(values) < 2:
                    status = "candidate values lack variation"
                elif not join_fields:
                    status = "numeric reference found without a sample join key"
                elif not matched:
                    status = "candidate reference did not match image samples"
                else:
                    status = "candidate reference matched; verify measurement independence"
                audits.append({
                    "file": path.name,
                    "field": str(field),
                    "numeric_rows": numeric_rows,
                    "distinct_numeric_values": len(values),
                    "join_fields": ", ".join(join_fields),
                    "matched_rows": matched,
                    "status": status,
                })
    if not audits:
        audits.append({
            "file": "", "field": "", "numeric_rows": 0,
            "distinct_numeric_values": 0, "join_fields": "", "matched_rows": 0,
            "status": "no candidate independent fatigue reference found",
        })
    return audits
