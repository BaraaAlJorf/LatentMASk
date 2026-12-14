"""Stay sampling, source loading and auditable modality views.

Card data_access examples, resolved by get_modality_view():
  ehr: {"variables": ["Heart Rate"], "time": {"mode": "first", "hours": 6}}
  ehr: {"time": {"mode": "last", "hours": 12}}
  ehr: {"time": {"mode": "range", "start": 6, "end": 24}}
  rr:  {"unit": "sentence_fraction", "start": 0.0, "end": 0.5}
  ps:  {"unit": "sentence_fraction", "start": 0.5, "end": 1.0}
None or "all" requests the whole enabled modality. EHR time bounds are
inclusive, relative to the source Hours column. Text bounds are start inclusive,
end exclusive. Sentence fractions select complete sentences using a deterministic
punctuation splitter with common abbreviation handling. Fractional sentence
indices are rounded down, so the second half receives the extra sentence when
the count is odd. The legacy "fraction" unit still uses character positions.

The architecture must use access tools to build prompts. A dataset record is a
source container, not a prompt. Tools enforce each agent's card permissions.
"""

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


MODALITIES = ("ehr", "cxr", "rr", "ps", "dx")
LABEL_KEYS = {"mortality": "in_hospital_mortality_48hr", "los": "los_7",
              "mortality24": "mortality24", "aki": "aki", "sepsis": "sepsis"}
PROBABILITY_KEYS = {"mortality": "mortality_probability", "los": "los_probability",
                    "mortality24": "mortality24_probability", "aki": "aki_probability", "sepsis": "sepsis_probability"}
SOURCE_KEYS = {
    "ehr": "ehr_timeseries_path", "cxr": "cxr_image_path",
    "rr": "radiology_report_text", "ps": "patient_summary_text",
}
EHR_VARIABLES = (
    "Capillary refill rate", "Diastolic blood pressure",
    "Fraction inspired oxygen", "Glasgow coma scale eye opening",
    "Glasgow coma scale motor response", "Glasgow coma scale total",
    "Glasgow coma scale verbal response", "Glucose", "Heart Rate", "Height",
    "Mean blood pressure", "Oxygen saturation", "Respiratory rate",
    "Systolic blood pressure", "Temperature", "Weight", "pH",
)
MISSING_TEXT = {
    "", "none", "null", "nan", "n/a", "not available", "cxr not available",
    "ehr data: not available", "ehr timeseries data not available.",
    "radiology report not available", "radiology report not available.",
    "patient summary not available", "patient summary not available.",
}


def _present(value):
    return isinstance(value, str) and value.strip().casefold() not in MISSING_TEXT


def _source_modalities(record):
    for key in SOURCE_KEYS.values():
        if record.get(key) is not None and not isinstance(record[key], str):
            raise ValueError(f"{key} must be text for stay {record.get('stay_id')}")
    return [mod for mod, key in SOURCE_KEYS.items() if _present(record.get(key))]


def _file_path(value, parent):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def _finite_number(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}.")
    return number


def _check_keys(mapping, allowed, name):
    unknown = set(mapping) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")


def read_ehr(path, max_hours=None):
    """Read nonempty measurements without imputation or a line cap."""
    if max_hours is not None:
        max_hours = _finite_number(max_hours, "max_hours")
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"EHR file has no variable columns: {path}")
        variables = [name.strip() for name in header[1:]]
        if any(not name for name in variables):
            raise ValueError(f"EHR file has an empty variable name: {path}")
        if len({name.casefold() for name in variables}) != len(variables):
            raise ValueError(f"EHR file has duplicate variable names: {path}")

        for row in reader:
            source_line = reader.line_num
            if not row or not any(cell.strip() for cell in row):
                continue
            try:
                hour = float(row[0])
            except ValueError as error:
                raise ValueError(f"Invalid EHR hour at {path}:{source_line}") from error
            if not math.isfinite(hour):
                raise ValueError(f"Nonfinite EHR hour at {path}:{source_line}")
            if len(row) > len(header) and any(cell.strip() for cell in row[len(header):]):
                raise ValueError(f"Extra EHR values at {path}:{source_line}")
            if hour < 0 or (max_hours is not None and hour > max_hours):
                continue
            values = [cell.strip() for cell in row[1:len(header)]]
            values.extend([""] * (len(variables) - len(values)))
            if any(values):
                rows.append({"hour": hour, "values": values, "source_line": source_line})

    if not rows:
        raise ValueError(f"EHR has no measurements in the selected observation window: {path}")
    return {"variables": variables, "rows": rows}


def _serialize_ehr(variables, rows, method="log", max_hours=None, max_lines=None):
    if method not in {"log", "summary", "delta"}:
        raise ValueError(f"Unsupported EHR serialization: {method}")
    if max_lines is not None and (isinstance(max_lines, bool) or max_lines < 2):
        raise ValueError("EHR log line cap must be at least 2.")
    if max_lines is not None and method != "log":
        raise ValueError("EHR log line cap only applies to log serialization.")
    if not rows:
        return "", False, []
    window = "all available hours" if max_hours is None else f"0-{max_hours:g}h"

    if method == "log":
        lines = [(None, f"EHR Clinical Time-Series Log ({window}):")]
        for row in rows:
            entries = [f"{name}={value}" for name, value in zip(variables, row["values"]) if value]
            if entries:
                lines.append((row["source_line"], f"[T+{row['hour']:.1f}h] {', '.join(entries)}"))
        truncated = max_lines is not None and len(lines) > max_lines
        if truncated:
            head = max(1, max_lines // 5)
            tail = max_lines - head
            lines = lines[:head] + [(None, "... [Intermediate Data Skipped] ...")] + lines[-tail:]
        return (
            "\n".join(text for _, text in lines), truncated,
            [source_line for source_line, _ in lines if source_line is not None],
        )

    title = "EHR Clinical Summary" if method == "summary" else "EHR Rate of Change"
    lines = [f"{title} ({window}):"]
    used_lines = set()
    for index, name in enumerate(variables):
        numeric = []
        for row in rows:
            try:
                value = float(row["values"][index])
            except ValueError:
                continue
            if math.isfinite(value):
                numeric.append((row["hour"], value))
                used_lines.add(row["source_line"])
        if not numeric:
            continue
        numeric.sort(key=lambda item: item[0])
        values = [value for _, value in numeric]
        if method == "summary":
            lines.append(
                f"- {name}: Mean {sum(values) / len(values):.2f} | Min {min(values):.2f}"
                f" | Max {max(values):.2f} | Last {values[-1]:.2f}"
            )
        else:
            delta = values[-1] - values[0]
            sign = "+" if delta > 0 else ""
            lines.append(
                f"- {name}: Initial {values[0]:.2f} | Final {values[-1]:.2f}"
                f" | Delta {sign}{delta:.2f}"
            )
    if len(lines) == 1:
        return "EHR Data: No valid numeric recordings in the selected view.", False, []
    return "\n".join(lines), False, sorted(used_lines)


def format_ehr_as_text(path, method="log", max_hours=None, max_lines=None):
    table = read_ehr(path, max_hours=max_hours)
    return _serialize_ehr(
        table["variables"], table["rows"], method, max_hours, max_lines
    )[0]


def calculate_ehr_density(path, max_hours=None):
    table = read_ehr(path, max_hours=max_hours)
    return sum(bool(value) for row in table["rows"] for value in row["values"])


def _ehr_partition(table, partition):
    if table.get("source_kind") == "critical_mm":
        from critical_data import ehr_partition
        return ehr_partition(table, partition)
    if partition is None or partition == "all":
        partition = {}
    if not isinstance(partition, dict):
        raise ValueError("An EHR partition must be 'all' or an object.")
    _check_keys(partition, {"variables", "time"}, "EHR partition")

    observed = table["variables"]
    lookup = {name.casefold(): name for name in EHR_VARIABLES}
    lookup.update({name.casefold(): name for name in observed})
    requested = partition.get("variables", "all")
    if requested == "all":
        requested = list(observed)
    elif not isinstance(requested, list) or not requested:
        raise ValueError("EHR variables must be 'all' or a nonempty list of names.")
    if any(not isinstance(name, str) or name.casefold() not in lookup for name in requested):
        raise ValueError(f"Unknown EHR variable in {requested}; use catalog or source header names.")
    requested = [lookup[name.casefold()] for name in requested]
    if len({name.casefold() for name in requested}) != len(requested):
        raise ValueError("Duplicate requested EHR variables.")
    requested_set = {name.casefold() for name in requested}
    indices = [i for i, name in enumerate(observed) if name.casefold() in requested_set]
    selected_names = [observed[i] for i in indices]

    time = partition.get("time", "all")
    if time == "all":
        time = {"mode": "all"}
    if not isinstance(time, dict):
        raise ValueError("EHR time must be 'all' or an object with a mode.")
    mode = time.get("mode", "all")
    last_hour = max((row["hour"] for row in table["rows"]), default=0.0)
    if mode == "all":
        _check_keys(time, {"mode"}, "EHR time")
        lower, upper = 0.0, last_hour
    elif mode in {"first", "last"}:
        _check_keys(time, {"mode", "hours"}, "EHR time")
        hours = _finite_number(time.get("hours"), "hours")
        if hours == 0:
            raise ValueError("EHR first/last hours must be positive.")
        lower, upper = (0.0, hours) if mode == "first" else (max(0.0, last_hour - hours), last_hour)
    elif mode == "range":
        _check_keys(time, {"mode", "start", "end"}, "EHR time")
        lower = _finite_number(time.get("start"), "start")
        upper = _finite_number(time.get("end"), "end")
        if lower > upper:
            raise ValueError("EHR time start must not exceed end.")
    else:
        raise ValueError(f"Unsupported EHR time mode: {mode}")

    rows = []
    for row in table["rows"]:
        if lower <= row["hour"] <= upper:
            values = [row["values"][i] for i in indices]
            if any(values):
                rows.append({**row, "values": values})
    metadata = {
        "requested_variables": requested,
        "selected_variables": selected_names,
        "variables_with_observations": [name for i, name in enumerate(selected_names)
                                        if any(row["values"][i] for row in rows)],
        "missing_variables": [name for name in requested if name.casefold() not in {v.casefold() for v in observed}],
        "time": {"mode": mode, "start": lower, "end": upper, "end_inclusive": True},
        "source_lines": [row["source_line"] for row in rows],
    }
    return selected_names, rows, metadata


def _sentence_boundaries(text):
    """Return source offsets after sentences, retaining the original text.

    End punctuation followed by whitespace or end of text marks a boundary.
    Common abbreviations, initials and numbered list prefixes are protected.
    A final fragment without end punctuation counts as one sentence.
    """
    abbreviations = {
        "dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "approx.", "cf.",
        "e.g.", "i.e.",
    }
    boundaries = [0]
    for match in re.finditer(r"""[.!?]+["'”’)\]]*(?:\s+|$)""", text):
        if text[match.start()] == ".":
            prefix = text[:match.start() + 1]
            token = prefix.split()[-1].lstrip("([{\"“").casefold()
            if token in abbreviations or re.fullmatch(r"(?:[a-z]\.)+", token):
                continue
            preceding_line = prefix[:-len(token)].rsplit("\n", 1)[-1]
            if token[:-1].isdigit() and not preceding_line.strip():
                continue
        if text[boundaries[-1]:match.end()].strip():
            boundaries.append(match.end())
    if text[boundaries[-1]:].strip():
        boundaries.append(len(text))
    return boundaries


def _text_partition(text, partition):
    if partition is None or partition == "all":
        return text, {"unit": "characters", "start": 0, "end": len(text), "end_inclusive": False}
    if not isinstance(partition, dict):
        raise ValueError("A text partition must be 'all' or an object.")
    _check_keys(partition, {"unit", "start", "end"}, "text partition")
    unit = partition.get("unit", "fraction")
    sentence_metadata = {}
    if unit in {"fraction", "sentence_fraction"}:
        start = _finite_number(partition.get("start", 0), "start")
        end = _finite_number(partition.get("end", 1), "end")
        if start > end or end > 1:
            raise ValueError("Text fractions must satisfy 0 <= start <= end <= 1.")
        if unit == "fraction":
            char_start, char_end = math.floor(start * len(text)), math.floor(end * len(text))
        else:
            boundaries = _sentence_boundaries(text)
            count = len(boundaries) - 1
            first, last = math.floor(start * count), math.floor(end * count)
            char_start, char_end = boundaries[first], boundaries[last]
            sentence_metadata = {
                "sentence_start": first,
                "sentence_end": last,
                "source_sentence_count": count,
                "selected_sentence_count": last - first,
                "sentence_splitter": "punctuation_abbreviations_v1",
            }
    elif unit in {"characters", "lines"}:
        lines = text.splitlines(keepends=True) if unit == "lines" else None
        size = len(text) if lines is None else len(lines)
        start, end = partition.get("start", 0), partition.get("end", size)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (start, end)):
            raise ValueError("Character and line positions must be nonnegative integers.")
        if start > end:
            raise ValueError("Text start must not exceed end.")
        first, last = min(start, size), min(end, size)
        if lines is None:
            char_start, char_end = first, last
        else:
            char_start = sum(map(len, lines[:first]))
            char_end = char_start + sum(map(len, lines[first:last]))
    else:
        raise ValueError(f"Unsupported text partition unit: {unit}")
    return text[char_start:char_end], {
        "unit": unit, "start": start, "end": end,
        "character_start": char_start, "character_end": char_end,
        "end_inclusive": False,
        **sentence_metadata,
    }


def get_modality_view(patient, modality, partition=None):
    """Return a permitted slice; the caller enforces agent permissions.

    Log text and access, not the PIL image object. For images, access identifies
    the source file and dimensions. This function never falls back to full data
    when a requested partition is empty or invalid.
    """
    if patient.get("source_kind") == "critical_mm" or modality == "dx":
        from critical_data import modality_view
        return modality_view(patient, modality, partition)
    if modality not in MODALITIES:
        raise ValueError(f"Unsupported modality: {modality}")
    source_available = modality in patient["available_modalities"]
    access = {"requested_partition": partition, "source_available": source_available}
    image = None

    if modality == "ehr":
        table = patient.get("ehr_data") or {"variables": [], "rows": []}
        variables, rows, details = _ehr_partition(table, partition)
        settings = patient["ehr_settings"]
        text, truncated, displayed = _serialize_ehr(
            variables, rows, settings["method"], settings["max_hours"], settings["max_lines"]
        )
        access.update(details)
        access.update({"source_path": patient.get("ehr_timeseries_path"),
                       "serialization": settings["method"], "truncated": truncated,
                       "displayed_source_lines": displayed,
                       "observed_time_range": [min(row["hour"] for row in rows), max(row["hour"] for row in rows)] if rows else None})
    elif modality in {"rr", "ps"}:
        source = patient[SOURCE_KEYS[modality]] if source_available else ""
        text, details = _text_partition(source, partition)
        access.update(details)
        access["source_field"] = SOURCE_KEYS[modality]
    else:
        if partition is not None and partition != "all":
            raise ValueError("Image partitioning is not enabled; request 'all'.")
        image = patient.get("pil_image") if source_available else None
        text = ""
        access.update({"source_path": patient.get("cxr_image_path"),
                       "size": list(image.size) if image is not None else None})

    available = source_available and (bool(text.strip()) if modality != "cxr" else image is not None)
    return {"modality": modality, "available": available, "text": text, "image": image,
            "status": "available" if available else ("empty_partition" if source_available else "unavailable"),
            "access": access}


class ClinicalDataset(Dataset):
    """Load modality content only for the selected stays, as batches request it."""

    def __init__(self, records, source_path, args):
        self.records = records
        self.parent = Path(source_path).parent
        self.modalities = tuple(args.modalities)
        self.ehr_settings = {"method": args.ehr_serialization,
                             "max_hours": args.ehr_max_hours,
                             "max_lines": args.ehr_max_lines}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        patient = dict(record)
        patient["labels"] = dict(record["labels"])
        source_available = _source_modalities(record)
        patient["source_available_modalities"] = source_available
        patient["available_modalities"] = [mod for mod in self.modalities if mod in source_available]
        patient["complete_case"] = all(mod in source_available for mod in MODALITIES)
        patient["ehr_settings"] = dict(self.ehr_settings)
        patient["ehr_variable_catalog"] = list(EHR_VARIABLES)
        patient["ehr_data"] = None
        patient["ehr_text"] = ""
        patient["ehr_truncated"] = False
        patient["pil_image"] = None
        patient["raw_lengths"] = {"ehr": 0, "rr": 0, "ps": 0}

        try:
            for mod in ("rr", "ps"):
                if mod in patient["available_modalities"]:
                    patient["raw_lengths"][mod] = len(patient[SOURCE_KEYS[mod]].split())
            if "ehr" in patient["available_modalities"]:
                path = _file_path(record["ehr_timeseries_path"], self.parent)
                patient["ehr_timeseries_path"] = str(path)
                table = read_ehr(path, max_hours=self.ehr_settings["max_hours"])
                patient["ehr_data"] = table
                patient["raw_lengths"]["ehr"] = sum(bool(value) for row in table["rows"] for value in row["values"])
                view = get_modality_view(patient, "ehr")
                patient["ehr_text"] = view["text"]
                patient["ehr_truncated"] = view["access"]["truncated"]
            if "cxr" in patient["available_modalities"]:
                path = _file_path(record["cxr_image_path"], self.parent)
                patient["cxr_image_path"] = str(path)
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    image.load()
                patient["pil_image"] = image
        except MemoryError:
            raise
        except Exception as error:
            raise RuntimeError(f"Could not load stay {record['stay_id']}: {error}") from error
        return patient


def _read_split(args, split):
    if args.dataset == "critical_mm":
        raise ValueError("Native loading uses its source descriptor directly, without a JSONL split.")
    explicit = getattr(args, f"{split}_data_path")
    path = Path(explicit).expanduser() if explicit else Path(args.data_dir).expanduser() / f"{split}.jsonl"
    path = path.resolve()
    records, seen = [], set()
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for line_number, raw in enumerate(tqdm(handle, desc=f"Reading {split} metadata", unit="stay"), start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                record = json.loads(raw.decode("utf-8-sig"))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(record, dict) or record.get("stay_id") is None or not str(record["stay_id"]).strip():
                raise ValueError(f"Missing stay_id at {path}:{line_number}")
            stay_id = str(record["stay_id"])
            if stay_id in seen:
                raise ValueError(f"Duplicate stay_id {stay_id} in {path}")
            seen.add(stay_id)
            records.append(record)
    if not records:
        raise ValueError(f"No records in {path}")
    return records, path, digest.hexdigest()


def _select_records(records, count, seed):
    if count == "all":
        return list(records)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Stay count must be a positive integer or 'all'.")
    if count > len(records):
        raise ValueError(f"Requested {count} stays, but only {len(records)} are eligible.")
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    return ordered[:count]


def custom_collate_fn(batch):
    return batch


def _make_loader(args, split, bundle, training=False):
    if args.dataset != "mimic":
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    if args.task not in LABEL_KEYS:
        raise ValueError(f"Unsupported task: {args.task}")
    if any(mod not in ("ehr", "cxr", "rr", "ps") for mod in args.modalities):
        raise ValueError(f"Supported modalities are {MODALITIES}")
    if args.ehr_serialization not in {"log", "summary", "delta"}:
        raise ValueError(f"Unsupported EHR serialization: {args.ehr_serialization}")

    source_records, path, source_hash = bundle
    eligible = source_records
    complete_filter = split == "train" and args.train_complete_cases_only
    if complete_filter:
        eligible = [row for row in eligible if all(mod in _source_modalities(row) for mod in args.modalities)]
    count = getattr(args, f"num_{split}_samples")
    selected = _select_records(eligible, count, args.seed)
    if not selected:
        raise ValueError(f"No eligible stays in {split}.")

    label_key = LABEL_KEYS[args.task]
    prepared = []
    for record in selected:
        labels = record.get("labels")
        if not isinstance(labels, dict):
            raise ValueError(f"Missing labels for stay {record['stay_id']}")
        try:
            value = float(labels[label_key])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid {label_key} for stay {record['stay_id']}") from error
        if value not in (0.0, 1.0):
            raise ValueError(f"Nonbinary {label_key} for stay {record['stay_id']}")
        prepared.append({**record, "labels": {**labels, label_key: int(value)}})

    stay_ids = [str(record["stay_id"]) for record in prepared]
    manifest = {
        "dataset": args.dataset, "task": args.task, "split": split,
        "source_path": str(path), "source_sha256": source_hash,
        "seed": args.seed, "requested_stays": count,
        "source_stays": len(source_records), "eligible_stays": len(eligible),
        "selected_stays": len(prepared), "stay_ids": stay_ids,
        "stay_ids_sha256": hashlib.sha256(json.dumps(stay_ids).encode("utf-8")).hexdigest(),
        "class_counts": dict(Counter(str(record["labels"][label_key]) for record in prepared)),
        "train_complete_cases_only_applied": complete_filter,
        "modalities": list(args.modalities), "ehr_serialization": args.ehr_serialization,
        "ehr_max_hours": args.ehr_max_hours, "ehr_max_lines": args.ehr_max_lines,
        "ehr_variable_catalog": list(EHR_VARIABLES),
        "partitioning": "Applied by access tools using the saved system card.",
    }
    directory = Path(args.output_dir) / "cohorts"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / f"{split}.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Existing cohort manifest differs: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Cohort: {len(prepared)} stays; manifest: {manifest_path}", flush=True)

    options = {
        "batch_size": args.batch_size if training else args.inference_batch_size,
        "shuffle": training, "num_workers": args.num_workers,
        "collate_fn": custom_collate_fn,
        "generator": torch.Generator().manual_seed(args.seed),
    }
    if args.num_workers > 0:
        options.update(multiprocessing_context="spawn", persistent_workers=True)
    return DataLoader(ClinicalDataset(prepared, path, args), **options)


def load_training_data(args):
    if args.dataset == "critical_mm":
        from critical_data import load_native
        return load_native(args, training=True)
    train_bundle = _read_split(args, "train")
    val_bundle = _read_split(args, "val")
    overlap = {str(row["stay_id"]) for row in train_bundle[0]} & {str(row["stay_id"]) for row in val_bundle[0]}
    if overlap:
        raise ValueError(f"Train and validation overlap by stay_id, for example: {sorted(overlap)[:5]}")
    return (
        _make_loader(args, "train", train_bundle, training=True),
        _make_loader(args, "val", val_bundle, training=False),
    )


def load_inference_data(args):
    if args.dataset == "critical_mm":
        from critical_data import load_native
        return load_native(args, training=False)
    if args.split not in {"train", "val", "test"}:
        raise ValueError("Inference split must be train, val or test.")
    # Frozen candidate evaluation always uses inference_batch_size, even on train.
    return _make_loader(args, args.split, _read_split(args, args.split), training=False)


# Vector mode uses these source units. Existing text formatting stays above.
def evidence_pieces(patient):
    """Observed EHR cells and section-aware sentences; never include labels.

    Images are inserted by VectorBackbone at its native merged visual-token
    resolution. Text pieces retain source offsets; source values are not
    included in diagnostic traces by the vector runtime.
    """
    if patient.get("source_kind") == "critical_mm":
        from critical_data import evidence_pieces as native_pieces
        return native_pieces(patient)
    pieces = []
    if "ehr" in patient["available_modalities"]:
        table = patient.get("ehr_data") or {"variables": [], "rows": []}
        settings = patient["ehr_settings"]
        _, _, displayed = _serialize_ehr(table["variables"], table["rows"],
            settings["method"], settings["max_hours"], settings["max_lines"])
        allowed_lines = set(displayed)
        for row in table["rows"]:
            if row["source_line"] not in allowed_lines:
                continue
            for name, value in zip(table["variables"], row["values"]):
                if not value:
                    continue
                pieces.append({"id": f"ehr:{row['source_line']}:{name}",
                    "modality": "ehr", "section": ["Measurements"],
                    "variable": name, "hour": row["hour"],
                    "source_line": row["source_line"],
                    "text": f"[T+{row['hour']:g}h] {name}={value}"})
    for modality in ("rr", "ps"):
        if modality in patient["available_modalities"]:
            pieces.extend(_section_sentences(patient[SOURCE_KEYS[modality]], modality))
    return pieces


def _section_sentences(text, modality):
    """Recognise explicit headings and preserve source character positions."""
    inline_sections = {"medications", "medication", "impression", "findings",
        "history", "assessment", "plan", "allergies", "diagnoses", "diagnosis",
        "past medical history", "chief complaint", "hospital course",
        "discharge medications", "indication", "comparison", "technique"}
    sections, output = [], []
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.strip()
        first = offset + len(line) - len(line.lstrip())
        markdown = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", body)
        heading = None
        if markdown:
            level = len(markdown[1])
            sections = sections[:level - 1]
            heading = markdown[2].rstrip(":").strip()
            sections.append(heading)
            body = ""
        elif body.endswith(":") and len(body) < 100 and not body.startswith(("-", "*")):
            sections = [body[:-1].strip()]
            body = ""
        elif ":" in body:
            prefix, remainder = body.split(":", 1)
            if prefix.strip().casefold() in inline_sections:
                sections = [prefix.strip()]
                first = text.find(remainder, first + len(prefix) + 1,
                                  offset + len(line))
                if first < 0:
                    raise RuntimeError("Could not map section text to its source.")
                body = remainder
        if body.strip():
            boundaries = _sentence_boundaries(body)
            for left, right in zip(boundaries, boundaries[1:]):
                raw = body[left:right]
                leading = len(raw) - len(raw.lstrip())
                trailing = len(raw.rstrip())
                start, end = first + left + leading, first + left + trailing
                sentence = text[start:end]
                if not sentence.strip():
                    continue
                section = list(sections) or ["Unsectioned"]
                output.append({"id": f"{modality}:{start}:{end}",
                    "modality": modality, "section": section,
                    "character_start": start, "character_end": end,
                    "text": f"[{' / '.join(section)}] {sentence}"})
        offset += len(line)
    return output


def evidence_permissions(patient, pieces, agents):
    """Candidate source-unit eligibility, before learned continuous weighting.

    Contextual frozen features can already contain information from other
    pieces. This is a routing boundary, not a guarantee of factual isolation.
    """
    if patient.get("source_kind") == "critical_mm":
        from critical_data import evidence_permissions as native_permissions
        return native_permissions(patient, pieces, agents)
    permissions = []
    for agent in agents:
        available = {}
        for modality, partition in agent.get("data_access", {}).items():
            if modality == "ehr":
                names, rows, _ = _ehr_partition(patient.get("ehr_data") or
                    {"variables": [], "rows": []}, partition)
                available[modality] = (set(names), {r["source_line"] for r in rows})
            elif modality in {"rr", "ps"}:
                source = patient.get(SOURCE_KEYS[modality], "") or ""
                _, details = _text_partition(source, partition)
                available[modality] = (details.get("character_start", 0),
                                      details.get("character_end", len(source)))
            elif modality == "cxr":
                available[modality] = True
        row = []
        for piece in pieces:
            modality = piece["modality"]
            allowed = modality in available
            if allowed and modality == "ehr":
                names, lines = available[modality]
                allowed = piece["variable"] in names and piece["source_line"] in lines
            elif allowed and modality in {"rr", "ps"}:
                left, right = available[modality]
                allowed = left <= piece["character_start"] and piece["character_end"] <= right
            row.append(bool(allowed))
        permissions.append(row)
    return permissions