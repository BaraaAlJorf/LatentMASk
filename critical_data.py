"""Direct CRITICAL-MM reader. All indices and bounded caches live in RAM.

Source Parquet files, native task labels and locked patient splits are read
without alteration. This module never writes a dataset or an index to disk.
"""
from collections import OrderedDict
from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm

COHORTS = ("eicu", "miiv", "nwicu", "omix", "sicdb", "inspire")
NATIVE_TASKS = ("mortality24", "aki", "sepsis")
STATIC = {"age": ("Age", "years"), "sex_male": ("Sex", ""),
          "weight": ("Admission weight", "kg"), "height": ("Height", "cm")}


def arrow():
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError("The native backend requires pyarrow in your llama3_env.") from error
    return pa, pc, ds, pq


def normalize_id(value, cohort):
    """Normalize only a known cohort prefix. Keep the original suffix intact."""
    if value is None:
        raise ValueError("Missing native identity.")
    if isinstance(value, (int, np.integer)):
        body = str(int(value))
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value != int(value):
            raise ValueError("Nonintegral numerical native identity.")
        body = str(int(value))
    else:
        body = str(value).strip()
    aliases = ("mimic_iv", "miiv") if cohort == "miiv" else (cohort,)
    for prefix in aliases:
        if body.startswith(prefix + "_"):
            body = body[len(prefix) + 1:]
            break
    if not body:
        raise ValueError("Empty native identity.")
    return cohort + "_" + body


def code_version(value):
    value = re.sub(r"[^a-z0-9]", "", str(value).casefold())
    if value in {"9", "09", "icd9", "icd9cm"}:
        return "icd9"
    if value in {"10", "icd10", "icd10cm"}:
        return "icd10"
    return value


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _number(value):
    return f"{float(value):g}" if _finite(value) else ""


def _file_identity(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    _, _, _, pq = arrow()
    metadata = pq.read_metadata(path)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "rows": metadata.num_rows, "row_groups": metadata.num_row_groups,
            "schema_sha256": hashlib.sha256(str(metadata.schema).encode()).hexdigest()}


class ByteLRU:
    def __init__(self, budget):
        self.budget = int(budget)
        self.values = OrderedDict()
        self.bytes = 0

    def get(self, key):
        if key not in self.values:
            return None
        value, size = self.values.pop(key)
        self.values[key] = value, size
        return value

    def put(self, key, value, size):
        if size > self.budget:
            return value
        if key in self.values:
            _, old_size = self.values.pop(key)
            self.bytes -= old_size
        while self.values and self.bytes + size > self.budget:
            _, (_, old_size) = self.values.popitem(last=False)
            self.bytes -= old_size
        self.values[key] = value, size
        self.bytes += size
        return value


@dataclass
class SampleIndex:
    stay_codes: np.ndarray
    hours: np.ndarray
    targets: np.ndarray
    split: str
    scanned: int
    eligible: int
    digest: str

    def __len__(self):
        return len(self.targets)




class CriticalSource:
    def __init__(self, args):
        pa, pc, ds, pq = arrow()
        self.root = Path(args.data_dir).expanduser().resolve()
        self.repo = Path(args.critical_mm_repo).expanduser().resolve()
        self.cohort, self.task = args.cohort, args.task
        if self.cohort not in COHORTS or self.task not in NATIVE_TASKS:
            raise ValueError("Choose one requested native cohort and task.")
        if self.cohort == "inspire" and self.task == "sepsis":
            raise ValueError("INSPIRE sepsis is outside the supplied task coverage.")
        self.modalities = list(args.modalities)
        if set(self.modalities) != {"ehr", "dx"}:
            raise ValueError("The requested native experiments use exactly ehr and dx.")
        self.history = args.hourly_history_hours
        self.ehr_method = args.ehr_serialization
        self.ram_bytes = args.native_ram_cache_mb * 1024**2
        folder = self.root / "processed" / self.task / self.cohort
        self.paths = {name: folder / f"{name}.parquet" for name in ("sta", "dyn", "outc")}
        split_folder = self.root / "processed/splits_patient" / self.task / self.cohort
        self.paths["split"] = split_folder / f"cv_rep_{args.cv_rep}_fold_{args.fold}.parquet"
        self.paths["split_manifest"] = split_folder / "manifest.json"
        for key in ("sta", "dyn", "outc", "split", "split_manifest"):
            if not self.paths[key].is_file():
                raise FileNotFoundError(self.paths[key])
        static_schema = pq.read_schema(self.paths["sta"]).names
        if not {"stay_id", "patient_id"}.issubset(static_schema):
            raise ValueError("Native static table needs real patient_id and stay_id fields.")
        columns = [c for c in ("stay_id", "patient_id", *STATIC) if c in static_schema]
        data = pq.read_table(self.paths["sta"], columns=columns).to_pydict()
        self.ids = [normalize_id(x, self.cohort) for x in data["stay_id"]]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Static native stay IDs are duplicated or ambiguously normalized.")
        self.lookup = {key: i for i, key in enumerate(self.ids)}
        self.patient_ids = [normalize_id(x, self.cohort) for x in data["patient_id"]]
        self.statics = {key: np.asarray([float(x) if _finite(x) else np.nan for x in
                       data.get(key, [None] * len(self.ids))], dtype=np.float32) for key in STATIC}
        assignments = pq.read_table(self.paths["split"], columns=["stay_id", "split"]).to_pydict()
        split_map = {}
        for stay, split in zip(assignments["stay_id"], assignments["split"]):
            key = normalize_id(stay, self.cohort)
            if key in split_map:
                raise ValueError("Duplicate native split assignment.")
            split = str(split)
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Unknown native split: {split}")
            split_map[key] = split
        if set(self.ids) - set(split_map):
            raise ValueError("Some static stays have no locked split assignment.")
        self.splits = np.asarray([split_map[key] for key in self.ids])
        patient_splits = {}
        for patient, split in zip(self.patient_ids, self.splits):
            if patient in patient_splits and patient_splits[patient] != split:
                raise ValueError("A native patient crosses the locked train/val/test splits.")
            patient_splits[patient] = split
        fields = pq.read_schema(self.paths["dyn"])
        if not {"stay_id", "hour"}.issubset(fields.names):
            raise ValueError("Native dynamic table requires stay_id and hour.")
        excluded = {"stay_id", "patient_id", "hour", "time", "label", "label_value", "label_time"}
        self.canonical = [name for name in fields.names if name not in excluded]
        for name in self.canonical:
            dtype = fields.field(name).type
            if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_null(dtype)):
                raise ValueError(f"Unexpected nonnumerical dynamic feature {name}: {dtype}")
        catalog_path = self.repo / "configs/concepts_loinc.csv"
        with catalog_path.open(newline="", encoding="utf-8-sig") as handle:
            catalog = {row["name"]: row for row in csv.DictReader(handle)}
        self.catalog = [{"canonical": name, "description": catalog.get(name, {}).get("description") or name,
                         "unit": catalog.get(name, {}).get("canonical_unit") or ""} for name in self.canonical]
        self.variables = [entry["description"] + (f" ({entry['unit']})" if entry["unit"] else "")
                          + f" [{entry['canonical']}]" for entry in self.catalog]
        self._reset_worker()
        self.raw_ids = {}
        # Only unique identity lookups, never entire dynamic values in memory.
        self.raw_ids["dyn"] = self._source_ids(self.paths["dyn"])
        modality_root = self.root / "processed/_modalities" / self.cohort
        for modality, directory in (("dx", "diagnoses"),):
            path = modality_root / directory / f"aligned_{self.task}.parquet"
            self.paths[modality] = path
            if modality in self.modalities and path.exists():
                self.raw_ids[modality] = self._source_ids(path)
        if not self.paths["dx"].is_file():
            raise FileNotFoundError(self.paths["dx"])
        for name in ("dyn", "dx"):
            if self.raw_ids.get(name) and not (set(self.raw_ids[name]) & set(self.ids)):
                raise ValueError(f"No {name} stay IDs match the native static table; check prefixes and source revisions.")
        self.descriptions = self._diagnosis_descriptions() if "dx" in self.modalities else {}
        self.provenance = {"backend": "critical_mm", "cohort": self.cohort, "task": self.task,
            "root": str(self.root), "cv_rep": args.cv_rep, "fold": args.fold,
            "history_hours": self.history, "pairing": "none" if self.task == "mortality24" else "strict_next_hour",
            "files": {key: _file_identity(path) for key, path in self.paths.items()
                      if path.suffix == ".parquet" and path.exists()},
            "split_manifest_sha256": hashlib.sha256(self.paths["split_manifest"].read_bytes()).hexdigest(),
            "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
            "dynamic_variables": self.catalog, "modalities": self.modalities, "notes_enabled": False}
        print(f"Native {self.cohort}/{self.task}: {len(self.ids)} stays, {len(self.canonical)} numerical variables; locked splits preserved.", flush=True)

    def _reset_worker(self):
        self._datasets = {}
        self._stay_cache = ByteLRU(getattr(self, "ram_bytes", 0))
        self._modality_cache = ByteLRU(getattr(self, "ram_bytes", 0))

    def __getstate__(self):
        state = dict(self.__dict__)
        for key in ("_datasets", "_stay_cache", "_modality_cache"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_worker()

    def _source_ids(self, path):
        _, _, _, pq = arrow()
        result = {}
        for batch in pq.ParquetFile(path).iter_batches(columns=["stay_id"], batch_size=131072):
            for raw in set(batch.column(0).to_pylist()):
                key = normalize_id(raw, self.cohort)
                if key in result and result[key] != raw:
                    raise ValueError(f"Ambiguous normalized source ID in {path}")
                result[key] = raw
        return result

    def _stay_table(self, name, code, columns=None):
        _, _, ds, _ = arrow()
        path = self.paths[name]
        if not path.exists():
            return None
        stay = self.ids[code]
        raw = self.raw_ids.get(name, {}).get(stay)
        if raw is None:
            return None
        if name not in self._datasets:
            self._datasets[name] = ds.dataset(path, format="parquet")
        return self._datasets[name].to_table(columns=columns, filter=ds.field("stay_id") == raw)

    def _diagnosis_descriptions(self):
        _, _, _, pq = arrow()
        path = self.root / "ehrfm/contexts_h/code_vocab.parquet"
        self.paths["vocab"] = path
        if not path.exists():
            raise FileNotFoundError(path)
        names = pq.read_schema(path).names
        code_column = next((c for c in ("code", "token", "concept", "code_str") if c in names), None)
        description_column = next((c for c in ("description", "desc", "name", "label") if c in names and c != code_column), None)
        if code_column is None or description_column is None:
            raise ValueError(f"Cannot identify code/description columns in {path}: {names}")
        result = {}
        for batch in pq.ParquetFile(path).iter_batches(columns=[code_column, description_column]):
            data = batch.to_pydict()
            for raw, description in zip(data[code_column], data[description_column]):
                parts = str(raw).split("//", 2)
                if len(parts) != 3 or parts[0] != "DX" or not isinstance(description, str) or not description.strip():
                    continue
                key = code_version(parts[1]), parts[2].replace(".", "").upper()
                if key in result and result[key] != str(description):
                    raise ValueError("Conflicting native diagnosis descriptions.")
                result[key] = str(description)
        return result


    def _modality_rows(self, modality, code):
        cached = self._modality_cache.get((modality, code))
        if cached is not None:
            return cached
        table = self._stay_table(modality, code, columns=["code", "code_system", "origin", "delta_h", "prior_visit_idx"])
        rows = table.to_pylist() if table is not None else []
        return self._modality_cache.put((modality, code), rows,
                                       max(1, len(rows)) * 1536)


    def complete_metadata(self, code, hour):
        # Used only for explicitly requested complete-case training filtering.
        if "dx" in self.modalities and not self._modality_rows("dx", code):
            return False
        if "ehr" in self.modalities:
            table = self.ehr(code, hour)
            if not any(v is not None for v in table["static"].values()) and not any(any(r["values"]) for r in table["rows"]):
                return False
        return True

    def samples(self, args, split):
        _, _, _, pq = arrow()
        requested = getattr(args, f"num_{split}_samples")
        count = None if requested == "all" else int(requested)
        complete_only = split == "train" and args.train_complete_cases_only
        rng = np.random.default_rng(args.seed)
        retained = []
        priorities = np.empty(0, dtype=np.float64)
        scanned, eligible = 0, 0
        previous_stay, previous_hour, closed_stays = None, None, set()
        columns = ["stay_id", "patient_id", "label_value"]
        if self.task != "mortality24":
            columns.append("hour")
        for batch in tqdm(pq.ParquetFile(self.paths["outc"]).iter_batches(columns=columns, batch_size=65536),
                          desc=f"Select {self.cohort}/{self.task}/{split}", unit="batch"):
            data = batch.to_pydict()
            codes, hours, targets = [], [], []
            scanned += len(data["stay_id"])
            for offset, raw in enumerate(data["stay_id"]):
                key = normalize_id(raw, self.cohort)
                code = self.lookup.get(key)
                raw_hour = 24 if self.task == "mortality24" else data["hour"][offset]
                if not _finite(raw_hour) or float(raw_hour) != int(raw_hour):
                    raise ValueError("Native target hour is not an integer.")
                hour = int(raw_hour)
                has_previous = previous_stay == key and previous_hour == hour - 1
                if self.task != "mortality24":
                    if key != previous_stay:
                        if key in closed_stays:
                            raise ValueError("Native outcomes are not contiguous by stay; strict pairing needs checking.")
                        if previous_stay is not None:
                            closed_stays.add(previous_stay)
                    elif hour <= previous_hour:
                        raise ValueError("Native outcome hours are duplicated or unsorted.")
                    previous_stay, previous_hour = key, hour
                if code is None or self.splits[code] != split:
                    continue
                if normalize_id(data["patient_id"][offset], self.cohort) != self.patient_ids[code]:
                    raise ValueError("Outcome/static patient identity mismatch.")
                label = data["label_value"][offset]
                if not _finite(label) or float(label) not in (0., 1.):
                    continue
                if self.task != "mortality24" and (hour < 1 or not has_previous):
                    continue
                if complete_only and not self.complete_metadata(code, hour):
                    continue
                codes.append(code); hours.append(hour); targets.append(int(label))
            eligible += len(codes)
            if not codes:
                continue
            values = (np.asarray(codes, np.int32), np.asarray(hours, np.int32), np.asarray(targets, np.uint8))
            if count is None:
                retained.append(values)
            else:
                ranks = rng.random(len(codes))
                if retained:
                    values = tuple(np.concatenate([old, new]) for old, new in zip(retained[0], values))
                    ranks = np.concatenate([priorities, ranks])
                indices = np.argpartition(ranks, min(count, len(ranks)) - 1)[:count]
                priorities = ranks[indices]
                retained = [tuple(value[indices] for value in values)]
        if not retained:
            raise ValueError(f"No eligible native examples for {split}.")
        values = tuple(np.concatenate([part[index] for part in retained]) for index in range(3))
        order = np.lexsort((values[1], values[0]))
        values = tuple(value[order] for value in values)
        if self.task == "mortality24":
            duplicate = np.any(values[0][1:] == values[0][:-1])
        else:
            duplicate = np.any((values[0][1:] == values[0][:-1]) & (values[1][1:] == values[1][:-1]))
        if duplicate:
            raise ValueError("Duplicate native prediction examples.")
        digest = hashlib.sha256()
        for array in values:
            digest.update(array.tobytes())
        print(f"Selected {len(values[0])}/{eligible} {split} prediction examples; "
              f"{len(np.unique(values[0]))} distinct stays.", flush=True)
        return SampleIndex(*values, split, scanned, eligible, digest.hexdigest())

    def ehr(self, code, hour):
        cached = self._stay_cache.get(code)
        if cached is None:
            table = self._stay_table("dyn", code, columns=["hour", *self.canonical])
            if table is None:
                all_hours = np.empty(0, np.float32)
                values = np.empty((0, len(self.canonical)), np.float32)
            else:
                data = table.to_pydict()
                all_hours = np.asarray(data["hour"], dtype=np.float64)
                values = np.stack([np.asarray(data[name], dtype=np.float32) for name in self.canonical], axis=1)
                order = np.argsort(all_hours, kind="stable")
                all_hours, values = all_hours[order], values[order]
                if not np.isfinite(all_hours).all() or np.any(all_hours < 0) or np.any(all_hours[1:] == all_hours[:-1]):
                    raise ValueError("Invalid or duplicated native dynamic hours.")
            cached = all_hours, values
            self._stay_cache.put(code, cached, all_hours.nbytes + values.nbytes)
        hours, values = cached
        if self.task != "mortality24" and not bool(np.any(hours == hour - 1)):
            raise ValueError(f"Native target h={hour} has no input grid row at h-1 for {self.ids[code]}.")
        start = 0 if self.task == "mortality24" or self.history == 0 else max(0, hour - self.history)
        selected = (hours >= start) & (hours <= 24 if self.task == "mortality24" else hours < hour)
        positions = np.flatnonzero(selected)
        rows = [{"hour": float(hours[i]), "source_line": int(i + 1),
                 "values": [_number(value) for value in values[i]]} for i in positions]
        static = {name: float(array[code]) if np.isfinite(array[code]) else None for name, array in self.statics.items()}
        return {"variables": self.variables, "canonical_variables": self.canonical, "catalog": self.catalog,
            "rows": rows, "static": static, "source_kind": "critical_mm",
            "input_window": {"start_hour": start, "end_hour": 24 if self.task == "mortality24" else hour,
                             "end_inclusive": self.task == "mortality24"},
            "numeric": {"values": values[positions].copy(), "hours": hours[positions].copy(),
                        "observed": np.isfinite(values[positions]),
                        "static_values": np.asarray([static[k] if static[k] is not None else np.nan for k in STATIC], np.float32),
                        "static_observed": np.asarray([static[k] is not None for k in STATIC], bool)}}

    def patient(self, samples, index):
        code, hour, label = int(samples.stay_codes[index]), int(samples.hours[index]), int(samples.targets[index])
        stay, task = self.ids[code], self.task
        sample_id = f"{self.cohort}/{task}/{stay}/h{hour}"
        ehr = self.ehr(code, hour)
        diagnoses = []
        if "dx" in self.modalities:
            for row in self._modality_rows("dx", code):
                if row.get("code") is None or row.get("code_system") is None:
                    continue
                code_string, version = str(row["code"]), code_version(row["code_system"])
                description = self.descriptions.get((version, code_string.replace(".", "").upper()))
                diagnoses.append({"code": code_string, "code_system": version,
                    "description": description or f"{version} {code_string}",
                    "delta_h": row.get("delta_h"), "origin": row.get("origin"),
                    "prior_visit_idx": row.get("prior_visit_idx")})
        observed_ehr = any(value is not None for value in ehr["static"].values()) or any(any(row["values"]) for row in ehr["rows"])
        availability = {"ehr": observed_ehr, "dx": bool(diagnoses)}
        available = [mod for mod in self.modalities if availability[mod]]
        return {"source_kind": "critical_mm", "sample_id": sample_id, "stay_id": stay,
            "subject_id": self.patient_ids[code], "dataset": self.cohort, "task": task,
            "split": samples.split, "prediction_hour": hour, "input_window": ehr["input_window"],
            "labels": {task: label}, "ehr_data": ehr, "ehr_static": ehr["static"],
            "ehr_settings": {"method": self.ehr_method, "max_hours": None, "max_lines": None},
            "ehr_truncated": False, "diagnoses": diagnoses,
            "available_modalities": available, "complete_case": all(availability[m] for m in self.modalities),
            "requested_modalities": self.modalities, "pil_image": None}


class CriticalDataset(Dataset):
    def __init__(self, source, samples, args):
        self.source, self.samples = source, samples
        self.records = self
        self.label_classes = set(int(x) for x in np.unique(samples.targets))
        codes = np.unique(samples.stay_codes)
        self.provenance = {**source.provenance, "split": samples.split, "seed": args.seed,
            "sampling_unit": "prediction_example", "selected_examples": len(samples),
            "selected_stays": len(codes), "selected_patients": len({source.patient_ids[i] for i in codes}),
            "source_outcome_rows": samples.scanned, "eligible_examples": samples.eligible,
            "selected_key_sha256": samples.digest,
            "train_complete_cases_only_applied": samples.split == "train" and args.train_complete_cases_only}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.source.patient(self.samples, index)


def load_native(args, training=False):
    source = CriticalSource(args)
    args.native_source_provenance = source.provenance
    result = []
    splits = ("train", "val") if training else (args.split,)
    for split in splits:
        dataset = CriticalDataset(source, source.samples(args, split), args)
        settings = dict(batch_size=args.batch_size if training and split == "train" else args.inference_batch_size,
                        sampler=NativeSampler(dataset, args.seed, training and split == "train"), num_workers=args.num_workers,
                        collate_fn=_list_collate, generator=torch.Generator().manual_seed(args.seed))
        if args.num_workers:
            settings.update(multiprocessing_context="spawn", persistent_workers=True)
        result.append(DataLoader(dataset, **settings))
    return tuple(result) if training else result[0]


def _list_collate(batch):
    return batch


def ehr_partition(table, partition):
    """Resolve native aliases, then narrow the already bounded time grid."""
    from data_utils import _ehr_partition
    partition = {} if partition is None or partition == "all" else dict(partition)
    if set(partition) - {"variables", "time"}:
        raise ValueError("Native EHR partitions accept variables and time.")
    aliases = {}
    for display, entry in zip(table.get("variables", []), table.get("catalog", [])):
        for alias in (display, entry["canonical"], entry["description"]):
            key = alias.casefold()
            if key in aliases and aliases[key] != display:
                raise ValueError(f"Ambiguous native variable alias: {alias}")
            aliases[key] = display
    for display in table.get("variables", []):
        aliases.setdefault(display.casefold(), display)
    static_aliases = {key: key for key in STATIC}
    static_aliases.update(sex="sex_male", **{"sex male": "sex_male"})
    requested = partition.get("variables", "all")
    if requested == "all":
        dynamic = list(table.get("variables", []))
        statics = list(STATIC)
    else:
        if not isinstance(requested, list) or not requested:
            raise ValueError("Native variables must be all or a nonempty list.")
        dynamic, statics = [], []
        for name in requested:
            key = str(name).casefold()
            if key in static_aliases:
                statics.append(static_aliases[key])
            elif key in aliases:
                dynamic.append(aliases[key])
            else:
                raise ValueError(f"Unknown native variable: {name}")
        if len(dynamic) != len(set(dynamic)) or len(statics) != len(set(statics)):
            raise ValueError("Duplicate native variable permission.")
    # The legacy partition helper sees only its ordinary table shape. It cannot
    # reload or widen the source window because the rows are already sliced.
    ordinary = {"variables": table.get("variables", []), "rows": table.get("rows", [])}
    if dynamic:
        names, rows, access = _ehr_partition(ordinary, {**partition, "variables": dynamic})
    else:
        names, rows, access = [], [], {"source_lines": [], "selected_variables": [], "missing_variables": []}
    access.update(requested_static=statics, static_values={key: table.get("static", {}).get(key) for key in statics},
                  outer_window=table.get("input_window"), canonical_variables=[
                      entry["canonical"] for display, entry in zip(table.get("variables", []), table.get("catalog", [])) if display in names])
    return names, rows, access


def diagnosis_partition(patient, partition):
    partition = {} if partition is None or partition == "all" else dict(partition)
    if set(partition) - {"codes", "code_systems", "origins", "prior_visit_indices"}:
        raise ValueError("Diagnosis partitions accept codes, code_systems, origins and prior_visit_indices.")
    requested_codes = None
    if "codes" in partition:
        requested_codes = set()
        for item in partition["codes"]:
            if not isinstance(item, dict) or set(item) != {"code", "code_system"}:
                raise ValueError("Each diagnosis code permission needs code and code_system.")
            requested_codes.add((code_version(item["code_system"]), str(item["code"]).replace(".", "").upper()))
    versions = {code_version(x) for x in partition["code_systems"]} if "code_systems" in partition else None
    selected = []
    for index, row in enumerate(patient.get("diagnoses", [])):
        version = code_version(row["code_system"])
        key = version, str(row["code"]).replace(".", "").upper()
        if requested_codes is not None and key not in requested_codes:
            continue
        if versions is not None and version not in versions:
            continue
        if "origins" in partition and row.get("origin") not in partition["origins"]:
            continue
        if "prior_visit_indices" in partition and row.get("prior_visit_idx") not in partition["prior_visit_indices"]:
            continue
        if _finite(row.get("delta_h")) and float(row["delta_h"]) < 0:
            raise ValueError("Native aligned diagnosis has a post-admission availability time.")
        selected.append((index, row))
    return selected


def _static_text(key, value):
    if not _finite(value):
        return ""
    if key == "sex_male":
        meanings = {0.: "female", 1.: "male", .5: "unknown"}
        if float(value) not in meanings:
            raise ValueError("Unexpected native sex_male value.")
        return "Sex: " + meanings[float(value)]
    title, unit = STATIC[key]
    return f"{title}: {_number(value)} {unit}".strip()


def modality_view(patient, modality, partition=None):
    from data_utils import _serialize_ehr
    access = {"requested_partition": partition, "source_available": modality in patient.get("available_modalities", [])}
    if modality == "dx":
        pairs = diagnosis_partition(patient, partition)
        text = []
        for _, row in pairs:
            line = f"{row['code_system']} {row['code']}: {row['description']}"
            if _finite(row.get("delta_h")):
                line += f"; known {_number(row['delta_h'])} hours before ICU admission"
            if row.get("prior_visit_idx") is not None:
                line += f"; native visit group {row['prior_visit_idx']}"
            text.append(line)
        access.update(source_indices=[index for index, _ in pairs], timing="native history known at ICU admission")
        available = bool(pairs)
        return {"modality": "dx", "available": available, "image": None,
                "text": "Diagnoses known at ICU admission:\n" + "\n".join(text) if text else "",
                "records": [row for _, row in pairs], "access": access,
                "status": "available" if available else ("empty_partition" if access["source_available"] else "unavailable")}
    if modality != "ehr":
        raise ValueError("The native backend uses ehr and dx only.")
    table = patient.get("ehr_data") or {"variables": [], "rows": [], "static": {}, "source_kind": "critical_mm"}
    names, rows, details = ehr_partition(table, partition)
    text, truncated, displayed = _serialize_ehr(names, rows,
        patient.get("ehr_settings", {}).get("method", "log"), None, None)
    statics = [_static_text(key, value) for key, value in details["static_values"].items() if _finite(value)]
    window = table.get("input_window") or patient.get("input_window")
    if window:
        sign = "<=" if window["end_inclusive"] else "<"
        prefix = f"Allowed hours: {window['start_hour']} <= hour {sign} {window['end_hour']}.\n"
    else:
        prefix = ""
    available = bool(statics) or any(any(row["values"]) for row in rows)
    access.update(details, displayed_source_lines=displayed, truncated=False,
                  static_missing=[key for key, value in details["static_values"].items() if not _finite(value)])
    numeric_values = np.asarray([[float(v) if v else np.nan for v in row["values"]] for row in rows], np.float32).reshape(len(rows), len(names))
    numeric = {"values": numeric_values, "hours": np.asarray([r["hour"] for r in rows]),
               "observed": np.isfinite(numeric_values),
               "static_values": {k: v for k, v in details["static_values"].items()},
               "static_observed": {k: _finite(v) for k, v in details["static_values"].items()}}
    return {"modality": "ehr", "available": available, "image": None,
            "text": prefix + "\n".join(statics + ([text] if text else [])) if available else "",
            "numeric": numeric, "access": access,
            "status": "available" if available else ("empty_partition" if access["source_available"] else "unavailable")}


def evidence_pieces(patient):
    from data_utils import _serialize_ehr
    output = []
    if "ehr" in patient.get("available_modalities", []):
        table = patient["ehr_data"]
        _, _, displayed = _serialize_ehr(table["variables"], table["rows"],
            patient["ehr_settings"]["method"], None, None)
        displayed = set(displayed)
        for key, value in table["static"].items():
            if _finite(value):
                output.append({"id": f"ehr:static:{key}", "modality": "ehr", "kind": "static",
                    "section": ["Static"], "variable": key, "text": _static_text(key, value)})
        for row in table["rows"]:
            if row["source_line"] not in displayed:
                continue
            for display, canonical, value in zip(table["variables"], table["canonical_variables"], row["values"]):
                if value:
                    output.append({"id": f"ehr:{row['source_line']}:{canonical}", "modality": "ehr",
                        "section": ["Measurements"], "variable": display, "canonical_variable": canonical,
                        "hour": row["hour"], "source_line": row["source_line"],
                        "text": f"[T+{row['hour']:g}h] {display}={value}"})
    if "dx" in patient.get("available_modalities", []):
        for index, row in diagnosis_partition(patient, "all"):
            single = {**patient, "diagnoses": [row]}
            text = modality_view(single, "dx")["text"]
            output.append({"id": f"dx:{index}:{row['code_system']}:{row['code']}", "modality": "dx",
                "section": ["Diagnoses known at ICU admission"], "diagnosis_index": index,
                "code": row["code"], "code_system": row["code_system"], "text": text})
    return output


def evidence_permissions(patient, pieces, agents):
    permissions = []
    for agent in agents:
        access = agent.get("data_access", {})
        names, lines, statics, diagnoses = set(), set(), set(), set()
        if "ehr" in access:
            selected, rows, meta = ehr_partition(patient["ehr_data"], access["ehr"])
            names, lines, statics = set(selected), {row["source_line"] for row in rows}, set(meta["requested_static"])
        if "dx" in access:
            diagnoses = {index for index, _ in diagnosis_partition(patient, access["dx"])}
        result = []
        for piece in pieces:
            allowed = False
            if piece["modality"] == "ehr" and "ehr" in access:
                allowed = (piece["variable"] in statics if piece.get("kind") == "static" else
                           piece["variable"] in names and piece["source_line"] in lines)
            elif piece["modality"] == "dx" and "dx" in access:
                allowed = piece["diagnosis_index"] in diagnoses
            result.append(bool(allowed))
        permissions.append(result)
    return permissions


class NativeSampler(Sampler):
    """Random example order with a reproducible, explicit resume offset."""
    def __init__(self, dataset, seed, shuffle):
        self.dataset, self.seed, self.shuffle = dataset, seed, shuffle
        self.epoch, self.start = 1, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = int(epoch), int(start)
        if not 0 <= self.start <= len(self.dataset):
            raise ValueError("Invalid native sampler resume offset.")

    def __len__(self):
        return len(self.dataset) - self.start

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(len(self.dataset), generator=torch.Generator().manual_seed(self.seed + self.epoch))
            for value in order[self.start:]:
                yield int(value)
        else:
            yield from range(self.start, len(self.dataset))


