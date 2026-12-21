"""Condition-level checkpoints for the paired BER sweeps (standard library only)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def _key(row):
    if "variant" in row:
        return row["config"], row["variant"]
    return row.get("algorithm", ""), row["config"], float(row["snr_db"])


def _read(path, fields):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream, strict=True)
        if rows.fieldnames != fields:
            raise ValueError(f"Unexpected CSV header in {path}. Use a fresh output directory.")
        result = list(rows)
        if any(None in row or None in row.values() for row in result):
            raise ValueError(f"Malformed record in {path}. Check it before resuming.")
        return result


def _write(path, fields, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class SweepResults:
    """Use one writer per directory. Only commit a condition after its last batch."""

    def __init__(self, output, manifest, summary_fields, batch_fields, *,
                 sources, rerun=False):
        output = Path(output)
        self.summary_path = output / "summary.csv"
        self.batch_path = output / "batch_details.csv"
        self.summary_fields = summary_fields
        self.batch_fields = batch_fields
        self.batch_size = manifest["batch_size"]
        self.n_batches = manifest["n_batches"]
        if self.batch_size <= 0 or self.n_batches <= 0:
            raise ValueError("Batch size and batch count must be positive.")
        if self.batch_size * self.n_batches != manifest["n_samples_per_snr"]:
            raise ValueError("Sample count does not match the requested batches.")

        # Round-trip tuples as JSON arrays before comparing with an existing run.
        root = Path(__file__).resolve().parent
        hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                  for name in (*sources, "H_Ising_ensemble_snr.py", Path(__file__).name)}
        payload = json.dumps(dict(manifest, source_sha256=hashes), indent=2, allow_nan=False)
        output.mkdir(parents=True, exist_ok=True)
        path = output / "manifest.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != json.loads(payload):
                raise ValueError(f"Settings or sources differ from {path}. Use a fresh output directory.")
        elif self.summary_path.exists() or self.batch_path.exists():
            raise ValueError(f"Missing {path} for existing results. Use a fresh output directory.")
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")

        self._summary = {}
        self._batches = defaultdict(list)
        self._pending = defaultdict(list)
        self.completed = set()
        for batch in _read(self.batch_path, batch_fields):
            self._batches[_key(batch)].append(batch)
        for row in _read(self.summary_path, summary_fields):
            key = _key(row)
            if key in self._summary:
                raise ValueError(f"Duplicate summary for {key}. Check {self.summary_path}.")
            self._summary[key] = row
            if not rerun and self._complete(row, self._batches[key]):
                self.completed.add(key)

    def _complete(self, row, batches):
        if len(batches) != self.n_batches:
            return False
        frames = self.batch_size * self.n_batches
        width = int(row["bits_per_frame"])
        errors = sum(int(b["batch_bit_errors"]) for b in batches)
        exact = sum(int(b["batch_exact_frames"]) for b in batches)
        return (
            sorted(int(b["batch"]) for b in batches) == list(range(1, self.n_batches + 1))
            and width > 0
            and all(int(b["batch_frames"]) == self.batch_size
                    and int(b["bits_per_frame"]) == width
                    and 0 <= int(b["batch_exact_frames"]) <= self.batch_size
                    and 0 <= int(b["batch_bit_errors"]) <= self.batch_size * width
                    for b in batches)
            and int(row["n_frames"]) == frames
            and int(row["total_bits"]) == frames * width
            and int(row["bit_errors"]) == errors
            and int(row["exact_frames"]) == exact
            and math.isclose(float(row["ber"]), errors / (frames * width))
            and math.isclose(float(row["exact_accuracy"]), exact / frames)
        )

    def record_batch(self, row):
        self._pending[_key(row)].append(row)

    def commit(self, row):
        key = _key(row)
        batches = self._pending.pop(key)
        if not self._complete(row, batches):
            raise ValueError(f"Inconsistent batches for {key}. Nothing committed.")
        # Replacing the group also removes stale partial batches after interruption.
        self._batches[key] = batches
        self._summary[key] = row
        _write(self.batch_path, self.batch_fields,
               (b for group in self._batches.values() for b in group))
        _write(self.summary_path, self.summary_fields, self._summary.values())
        self.completed.add(key)
