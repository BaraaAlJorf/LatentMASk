"""Predictor and system metrics for full and complete modality cohorts.

Confidence ECE uses the supplied two-class definition: samples are
[P(No), P(Yes)], confidence is max(samples), prediction is argmax(samples),
and bins are (lower, upper]. In particular, argmax chooses class 0 at a tie.

Per predictor: AUROC, AUPRC (average precision), confidence ECE.
Aggregate: the same metrics plus Brier, Bernoulli NLL and accuracy at p >= 0.5.
Aggregate probabilities must match their declared mean or weighted mean.
Omitted predictors and failed stays have explicit coverage counts, never fabricated probabilities.

Outputs: evaluation.json and metrics.csv. The return value is a flat metrics
dictionary for main.py to save as metrics.json and send to W&B.
Undefined ranking metrics are None for empty or single-class cohorts.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm


TASK_KEYS = {
    "mortality": ("in_hospital_mortality_48hr", "mortality_probability"),
    "los": ("los_7", "los_probability"),
    "mortality24": ("mortality24", "mortality24_probability"),
    "aki": ("aki", "aki_probability"),
    "sepsis": ("sepsis", "sepsis_probability"),
}
PREDICTOR_METRICS = ("auroc", "auprc", "confidence_ece")
AGGREGATE_METRICS = PREDICTOR_METRICS + ("brier", "nll", "accuracy")


def _labels(value):
    labels = np.asarray(value, dtype=float)
    if labels.ndim != 1 or not np.all(np.isfinite(labels)) or not np.all(np.isin(labels, [0, 1])):
        raise ValueError("True labels must be a one-dimensional array of 0 and 1.")
    return labels.astype(int)


def expected_calibration_error(samples, true_labels, M=5):
    """Confidence ECE using the user's uniform-bin, two-class definition."""
    samples = np.asarray(samples, dtype=float)
    true_labels = _labels(true_labels)
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError("M must be a positive integer.")
    if samples.ndim != 2 or samples.shape != (len(true_labels), 2) or not len(samples):
        raise ValueError("samples must have shape (n, 2), with n > 0.")
    if not np.all(np.isfinite(samples)) or np.any(samples < 0) or np.any(samples > 1):
        raise ValueError("Class probabilities must be finite and between 0 and 1.")
    if not np.allclose(samples.sum(axis=1), 1.0, rtol=1e-7, atol=1e-8):
        raise ValueError("The two class probabilities must sum to 1.")

    bin_boundaries = np.linspace(0, 1, M + 1)
    confidences = np.max(samples, axis=1)
    predicted_label = np.argmax(samples, axis=1)
    accuracies = predicted_label == true_labels

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = np.logical_and(confidences > bin_lower, confidences <= bin_upper)
        prob_in_bin = in_bin.mean()
        if prob_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prob_in_bin
    return float(ece)


def _probability(value, location):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Expected a probability, not a boolean: {location}")
    try:
        probability = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid probability: {location}") from error
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Probability outside [0, 1] or nonfinite: {location}")
    return probability


def _extract_results(results, task):
    if isinstance(results, PredictionBuffer):
        if task is not None and results.task != task:
            raise ValueError("Metric buffer and requested task differ.")
        return results.arrays()
    if not results:
        raise ValueError("No predictions to evaluate.")
    declared_tasks = {row.get("task") for row in results if row.get("task") is not None}
    if task is None:
        if len(declared_tasks) != 1:
            raise ValueError("Supply task explicitly when predictions do not identify one task.")
        task = next(iter(declared_tasks))
    if task not in TASK_KEYS or declared_tasks - {task}:
        raise ValueError("Predictions must belong to one supported task.")
    label_key, probability_key = TASK_KEYS[task]

    predictors = list(dict.fromkeys(key for row in results for key in
        row.get("predictor_ids", list(row.get("agent_probabilities", {})))))
    labels, aggregate, complete, seen = [], [], [], set()
    probabilities = {predictor: [] for predictor in predictors}

    for row in results:
        if row.get("stay_id") is None or not str(row["stay_id"]).strip():
            raise ValueError("Every result must identify its stay_id.")
        stay_id = str(row.get("sample_id", row["stay_id"]))
        if stay_id in seen:
            raise ValueError(f"Duplicate evaluated stay: {stay_id}")
        seen.add(stay_id)
        ground_truth = row.get("ground_truth")
        if not isinstance(ground_truth, dict) or label_key not in ground_truth:
            raise ValueError(f"Missing ground truth {label_key} for stay {stay_id}.")
        labels.append(ground_truth[label_key])
        values = row.get("agent_probabilities")
        if not isinstance(values, dict) or set(values) - set(predictors):
            raise ValueError(f"Invalid predictor map for stay {stay_id}.")
        current = []
        for predictor in predictors:
            value = _probability(values[predictor], f"stay {stay_id}, predictor {predictor}") if predictor in values else np.nan
            probabilities[predictor].append(value)
            if np.isfinite(value):
                current.append(value)
        stored = row.get("predictions", {})
        if not current:
            if row.get("prediction_available") is not False or stored.get(probability_key) is not None:
                raise ValueError(f"Missing predictions must be explicitly flagged for stay {stay_id}.")
            aggregate.append(np.nan)
        else:
            if row.get("prediction_available") is False:
                raise ValueError("A failed stay contains predictor probabilities.")
            method = row.get("aggregation", "mean")
            if method == "weighted_mean":
                weights = row.get("predictor_weights")
                if not isinstance(weights, dict) or set(weights) != set(values):
                    raise ValueError(f"Weighted aggregation needs one weight per predictor: {stay_id}.")
                weights = {key: _probability(value, f"stay {stay_id}, weight {key}")
                           for key, value in weights.items()}
                mass = math.fsum(weights.values())
                if mass <= 0 or not math.isclose(mass, 1.0, abs_tol=1e-6):
                    raise ValueError(f"Prediction weights must sum to one: {stay_id}.")
                expected = math.fsum(weights[key] * float(values[key]) for key in values) / mass
            elif method == "mean":
                expected = math.fsum(current) / len(current)
            else:
                raise ValueError(f"Unknown aggregation: {method}")
            stored_probability = _probability(stored.get(probability_key), f"stay {stay_id}, aggregate")
            relative, absolute = (1e-7, 1e-8) if method == "mean" else (1e-6, 1e-7)
            if not math.isclose(stored_probability, expected, rel_tol=relative, abs_tol=absolute):
                description = "predictor mean" if method == "mean" else "declared weighted aggregation"
                raise ValueError(f"Stored aggregate differs from {description} for stay {stay_id}.")
            aggregate.append(expected)
        if not isinstance(row.get("complete_case"), (bool, np.bool_)):
            raise ValueError(f"Missing or invalid complete_case flag for stay {stay_id}.")
        complete.append(bool(row["complete_case"]))

    return (
        task, _labels(labels), {key: np.asarray(value, dtype=float) for key, value in probabilities.items()},
        np.asarray(aggregate, dtype=float), np.asarray(complete, dtype=bool),
    )


def _point_metrics(labels, probabilities, ece_bins, aggregate=False):
    finite = np.isfinite(probabilities)
    labels, probabilities = labels[finite], probabilities[finite]
    names = AGGREGATE_METRICS if aggregate else PREDICTOR_METRICS
    result = {name: None for name in names}
    if not len(labels):
        return result
    if len(np.unique(labels)) == 2:
        result["auroc"] = float(roc_auc_score(labels, probabilities))
        result["auprc"] = float(average_precision_score(labels, probabilities))
    samples = np.column_stack((1.0 - probabilities, probabilities))
    result["confidence_ece"] = expected_calibration_error(samples, labels, M=ece_bins)
    if aggregate:
        clipped = np.clip(probabilities, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        result["brier"] = float(np.mean((probabilities - labels) ** 2))
        result["nll"] = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)))
        result["accuracy"] = float(np.mean((probabilities >= 0.5) == labels))
    return result


def _cohort_metrics(labels, predictors, aggregate, *, ece_bins, bootstraps, seed, name):
    n = len(labels)
    n_positive = int(np.sum(labels))
    output = {
        "n": n, "n_positive": n_positive, "n_negative": n - n_positive,
        "n_available": int(np.isfinite(aggregate).sum()), "n_failed": int((~np.isfinite(aggregate)).sum()),
        "coverage": float(np.isfinite(aggregate).mean()) if n else None,
        "status": "empty" if n == 0 else ("no_predictions" if not np.isfinite(aggregate).any() else ("single_class" if len(np.unique(labels)) < 2 else "ok")),
        "predictors": {key: _point_metrics(labels, values, ece_bins) for key, values in predictors.items()},
        "aggregate": _point_metrics(labels, aggregate, ece_bins, aggregate=True),
    }
    # A shared resample is used for every predictor and the aggregate.
    series = [(key, values, False, output["predictors"][key]) for key, values in predictors.items()]
    series.append((None, aggregate, True, output["aggregate"]))
    draws = [{metric: [] for metric in (AGGREGATE_METRICS if is_aggregate else PREDICTOR_METRICS)}
             for _, _, is_aggregate, _ in series]
    if n and bootstraps:
        rng = np.random.default_rng(seed)
        for _ in tqdm(range(bootstraps), desc=f"Bootstrap: {name}", unit="resample"):
            indices = rng.integers(0, n, size=n)
            sampled_labels = labels[indices]
            for index, (_, values, is_aggregate, _) in enumerate(series):
                metrics = _point_metrics(sampled_labels, values[indices], ece_bins, aggregate=is_aggregate)
                for metric, value in metrics.items():
                    if value is not None:
                        draws[index][metric].append(value)
    for index, (_, values, _, metrics) in enumerate(series):
        metrics["n"] = int(np.isfinite(values).sum())
        metrics["confidence_intervals"] = {
            metric: [float(value) for value in np.percentile(values, [2.5, 97.5])] if values else None
            for metric, values in draws[index].items()
        }
        metrics["bootstrap_valid_resamples"] = {metric: len(values) for metric, values in draws[index].items()}
    return output


def evaluate_predictions(results, output_dir, system_name="system", *, task=None,
                         ece_bins=5, bootstraps=1000, seed=42):
    """Save structured and CSV metrics; return flat numeric values for W&B."""
    if isinstance(ece_bins, bool) or not isinstance(ece_bins, (int, np.integer)) or ece_bins < 1:
        raise ValueError("ece_bins must be a positive integer.")
    if isinstance(bootstraps, bool) or not isinstance(bootstraps, (int, np.integer)) or bootstraps < 0:
        raise ValueError("bootstraps must be a nonnegative integer.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    seed = int(seed)
    task, labels, predictors, aggregate, complete = _extract_results(results, task)
    cohorts = {}
    for name, mask in (("full", np.ones(len(labels), dtype=bool)), ("complete_case", complete)):
        if name == "complete_case" and np.all(complete):
            cohorts[name] = cohorts["full"]
            continue
        cohorts[name] = _cohort_metrics(
            labels[mask], {key: value[mask] for key, value in predictors.items()}, aggregate[mask],
            ece_bins=ece_bins, bootstraps=bootstraps, seed=seed, name=name,
        )
    report = {
        "system_name": system_name, "task": task,
        "settings": {
            "ece_bins": int(ece_bins), "ece_samples": "[P(No), P(Yes)]",
            "ece_confidence": "max class probability", "ece_prediction": "argmax; class 0 wins exact ties",
            "ece_bin_intervals": "(lower, upper]", "positive_class": 1,
            "auprc_method": "average_precision_score", "aggregation": (results.aggregation if isinstance(results, PredictionBuffer) else ("weighted_mean" if any(r.get("aggregation") == "weighted_mean" for r in results) else "mean")),
            "accuracy_rule": "P(Yes) >= 0.5 predicts class 1", "nll_epsilon": float(np.finfo(float).eps),
            "bootstraps": int(bootstraps), "bootstrap_unit": "prediction_example" if isinstance(results, PredictionBuffer) else "stay", "bootstrap_seed": seed,
            "confidence_interval": "95% percentile",
            "undefined_ranking_metrics": "null for empty or single-class cohorts",
        },
        "cohorts": cohorts,
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    flat, rows = {}, []
    for cohort_name, cohort in cohorts.items():
        for key in ("n", "n_positive", "n_negative", "n_available", "n_failed", "coverage"):
            flat[f"{cohort_name}/{key}"] = cohort[key]
        series = [("predictor", key, value) for key, value in cohort["predictors"].items()]
        series.append(("aggregate", report["settings"]["aggregation"], cohort["aggregate"]))
        for scope, predictor, metrics in series:
            prefix = (f"{cohort_name}/predictors/{predictor}" if scope == "predictor"
                      else f"{cohort_name}/aggregate")
            names = PREDICTOR_METRICS if scope == "predictor" else AGGREGATE_METRICS
            for metric in names:
                flat[f"{prefix}/{metric}"] = metrics[metric]
                interval = metrics["confidence_intervals"][metric]
                if interval is not None:
                    flat[f"{prefix}/{metric}_ci_low"], flat[f"{prefix}/{metric}_ci_high"] = interval
            rows.append({"cohort": cohort_name, "scope": scope, "predictor": predictor, "n": metrics["n"], "n_total": cohort["n"],
                         **{metric: metrics.get(metric) for metric in AGGREGATE_METRICS}})
    columns = ["cohort", "scope", "predictor", "n", "n_total", *AGGREGATE_METRICS]
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluation report: {directory / 'evaluation.json'}", flush=True)
    print(f"Metrics table: {directory / 'metrics.csv'}", flush=True)
    return flat


class PredictionBuffer:
    """Compact exact metric inputs. Traces stay in the streaming result file."""
    def __init__(self, capacity, task, predictors, aggregation="weighted_mean"):
        self.task, self.predictors, self.aggregation = task, list(predictors), aggregation
        self.capacity, self.count = int(capacity), 0
        self.labels = np.empty(capacity, np.uint8)
        self.complete = np.empty(capacity, bool)
        self.aggregate = np.empty(capacity, np.float64)
        self.probabilities = {key: np.empty(capacity, np.float64) for key in self.predictors}

    def __len__(self):
        return self.count

    def extend(self, rows):
        if not rows:
            return
        _, labels, predictors, aggregate, complete = _extract_results(rows, self.task)
        if set(predictors) != set(self.predictors):
            raise ValueError("Metric buffer predictor set changed.")
        end = self.count + len(rows)
        if end > self.capacity:
            raise ValueError("More predictions than selected native examples.")
        selection = slice(self.count, end)
        self.labels[selection], self.complete[selection], self.aggregate[selection] = labels, complete, aggregate
        for key in self.predictors:
            self.probabilities[key][selection] = predictors[key]
        self.count = end

    def append(self, row):
        self.extend([row])

    def arrays(self):
        if not self.count:
            raise ValueError("No predictions in metric buffer.")
        return self.task, self.labels[:self.count], {key: value[:self.count] for key, value in self.probabilities.items()}, self.aggregate[:self.count], self.complete[:self.count]

    def state_dict(self):
        import torch
        count = self.count
        return {"count": count, "labels": torch.from_numpy(self.labels[:count].copy()),
                "complete": torch.from_numpy(self.complete[:count].copy()),
                "aggregate": torch.from_numpy(self.aggregate[:count].copy()),
                "probabilities": {key: torch.from_numpy(value[:count].copy()) for key, value in self.probabilities.items()}}

    def load_state_dict(self, state):
        count = state["count"]
        if count > self.capacity or set(state["probabilities"]) != set(self.predictors):
            raise ValueError("Incompatible saved metric buffer.")
        self.count = count
        self.labels[:count] = state["labels"].numpy()
        self.complete[:count] = state["complete"].numpy()
        self.aggregate[:count] = state["aggregate"].numpy()
        for key, value in self.probabilities.items():
            value[:count] = state["probabilities"][key].numpy()
