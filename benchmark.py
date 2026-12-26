"""Evaluate seizure detection on sampled CHB-MIT EEG excerpts."""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/"
DATA = Path("data")
LEADS = ("FP1-F7", "F7-T7", "FP2-F8", "F8-T8")
CLIP = 900
WINDOW = 4
FS = 256


def fetch(name, byte_range=None):
    path = DATA / (
        name if byte_range is None else f"{name}.{byte_range[0]}-{byte_range[1]}"
    )
    if path.exists():
        return path.read_bytes()
    headers = (
        {}
        if byte_range is None
        else {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"}
    )
    request = urllib.request.Request(BASE + name, headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=75) as response:
                if byte_range is not None and (
                    response.status != 206
                    or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {byte_range[0]}-{byte_range[1]}/"
                    )
                ):
                    raise OSError("Unexpected EEG byte range.")
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def edf_header(file):
    fixed = fetch(file, (0, 255)).decode("ascii")
    size = int(fixed[184:192])
    records = int(fixed[236:244])
    duration = float(fixed[244:252])
    channels = int(fixed[252:256])
    if duration != 1 or records < 1:
        raise ValueError(
            "This benchmark expects positive counts of one-second EDF records."
        )
    data = fetch(file, (256, size - 1)).decode("ascii")
    fields = []
    offset = 0
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8):
        fields.append(
            [
                data[offset + i * width : offset + (i + 1) * width].strip()
                for i in range(channels)
            ]
        )
        offset += width * channels
    return size, records, fields


def make_clip(file, events, start, length, header):
    size, _, fields = header
    labels, _, units, pmin, pmax, dmin, dmax, _, rates = fields
    leads = [labels.index(lead) for lead in LEADS]
    rates = np.asarray(rates, dtype=int)
    values_per_record = int(rates.sum())
    if any(rates[i] != FS or units[i].lower() != "uv" for i in leads):
        raise ValueError("Unexpected units or sample rate in selected channels.")
    lo = size + start * values_per_record * 2
    hi = lo + length * values_per_record * 2 - 1
    raw = np.frombuffer(fetch(file, (lo, hi)), dtype="<i2").reshape(
        length, values_per_record
    )
    columns = []
    for i in leads:
        offset = int(rates[:i].sum())
        scale = (float(pmax[i]) - float(pmin[i])) / (float(dmax[i]) - float(dmin[i]))
        columns.append(
            (
                (raw[:, offset : offset + FS] - float(dmin[i])) * scale + float(pmin[i])
            ).flatten()
        )
    samples = np.stack(columns, axis=1).reshape(
        length // WINDOW, WINDOW * FS, len(leads)
    )
    frequencies, density = welch(samples, fs=FS, axis=1, nperseg=FS)
    bands = [
        np.log10(
            density[:, (frequencies >= a) & (frequencies < b), :].sum(axis=1) + 1e-10
        )
        for a, b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    ]
    features = np.concatenate(
        [
            np.log1p(samples.std(axis=1)),
            np.log1p(np.abs(np.diff(samples, axis=1)).mean(axis=1)),
            *bands,
        ],
        axis=1,
    )
    intervals = [
        (max(0, a - start), min(length, b - start))
        for a, b in events
        if a < start + length and b > start
    ]
    windows = np.arange(len(samples)) * WINDOW
    target = (
        np.any([((windows < b) & (windows + WINDOW > a)) for a, b in intervals], axis=0)
        if intervals
        else np.zeros(len(windows), dtype=bool)
    )
    return features, target.astype(int), intervals


def load_case(case):
    text = fetch(f"{case}/{case}-summary.txt").decode(errors="replace")
    found = {True: None, False: None}
    for block in re.split(r"File Name:\s*", text)[1:]:
        file = case + "/" + block.splitlines()[0].strip()
        starts = re.findall(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+)", block, re.I)
        ends = re.findall(r"Seizure(?:\s+\d+)? End Time:\s*(\d+)", block, re.I)
        count = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        if not count or len(starts) != len(ends) or len(starts) != int(count[1]):
            raise ValueError(f"Could not parse the event annotations for {case}.")
        intervals = list(zip(map(int, starts), map(int, ends)))
        key = bool(intervals)
        if found[key] is not None:
            continue
        header = edf_header(file)
        if not set(LEADS) <= set(header[2][0]):
            continue
        length = min(CLIP, header[1]) // WINDOW * WINDOW
        if length == 0:
            continue
        start = (
            min(max(0, (sum(intervals[0]) - length) // 2), header[1] - length)
            if key
            else 0
        )
        found[key] = make_clip(file, intervals, start, length, header)
        if all(value is not None for value in found.values()):
            break
    if not all(value is not None for value in found.values()):
        return case, None
    return case, list(found.values())


def alerts(scores, threshold, events):
    padded = np.r_[False, scores >= threshold, False].astype(int)
    starts = np.flatnonzero(np.diff(padded) == 1) * WINDOW
    ends = np.flatnonzero(np.diff(padded) == -1) * WINDOW
    overlap = [
        (a < end and b > start) for start, end in zip(starts, ends) for a, b in events
    ]
    matched = np.asarray(overlap, dtype=bool).reshape(len(starts), len(events))
    return int(matched.any(axis=0).sum()), int((~matched.any(axis=1)).sum())


def run():
    files = fetch("RECORDS-WITH-SEIZURES").decode().split()
    cases = sorted({file.split("/")[0] for file in files})
    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(load_case, cases))
    clips, features, target, patient = [], [], [], []
    offset = 0
    for case, data in loaded:
        if data is None:
            continue
        for x, y, intervals in data:
            clips.append((slice(offset, offset + len(y)), intervals))
            offset += len(y)
            features.extend(x)
            target.extend(y)
            patient.extend(["chb01" if case == "chb21" else case] * len(y))
    x, y, groups = map(np.asarray, (features, target, patient))
    folds = [test for _, test in GroupKFold(5).split(x, y, groups)]
    fold_results = []
    for i, test in enumerate(folds):
        val = folds[(i + 1) % len(folds)]
        train = np.concatenate(
            [idx for j, idx in enumerate(folds) if j not in {i, (i + 1) % len(folds)}]
        )
        if set(groups[train]) & (set(groups[test]) | set(groups[val])) or set(
            groups[val]
        ) & set(groups[test]):
            raise ValueError("A person appears in multiple partitions.")
        for name, model in (
            ("Class prior", None),
            (
                "Logistic regression",
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            ),
            (
                "Gradient boosting",
                HistGradientBoostingClassifier(max_iter=120, random_state=42),
            ),
        ):
            score = np.full(len(test), float(y[train].mean()))
            result = {
                "fold": i + 1,
                "model": name,
                "test_people": len(set(groups[test])),
                "test_windows": len(test),
                "positive_windows": int(y[test].sum()),
            }
            if model is not None:
                model.fit(x[train], y[train])
                p, r, thresholds = precision_recall_curve(
                    y[val], model.predict_proba(x[val])[:, 1]
                )
                f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
                cutoff = thresholds[np.argmax(f1)]
                score = model.predict_proba(x[test])[:, 1]
                scores = np.full(len(y), np.nan)
                scores[test] = score
                detected = false = total = 0
                for span, events in clips:
                    if np.isfinite(scores[span]).all():
                        hit, miss = alerts(scores[span], cutoff, events)
                        detected += hit
                        false += miss
                        total += len(events)
                result.update(
                    threshold=float(cutoff),
                    detected_events=detected,
                    events=total,
                    false_alerts=false,
                    recorded_hours=len(test) * WINDOW / 3600,
                )
            result.update(
                roc_auc=float(roc_auc_score(y[test], score)),
                average_precision=float(average_precision_score(y[test], score)),
            )
            fold_results.append(result)
    report = {
        "people": len(set(groups)),
        "clips": len(clips),
        "windows": len(y),
        "positive_windows": int(y.sum()),
        "excluded_case_count": sum(data is None for _, data in loaded),
        "fold_metrics": fold_results,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Evaluated {len(set(groups))} people and {len(y)} windows.")


if __name__ == "__main__":
    run()
