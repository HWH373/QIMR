"""CPU-only regression checks for resume and rerun behavior."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sweep_results import SweepResults


class SweepTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.protocol = dict(batch_size=4, n_batches=2, n_samples_per_snr=8,
                             quick=True, seed=7, grid=(20, 25), budget={"iterations": 5})
        self.summary = dict(config="demo", snr_db=20, n_frames=8, bits_per_frame=4,
                            total_bits=32, bit_errors=2, exact_frames=6, ber=2/32, exact_accuracy=6/8)
        self.batch = dict(config="demo", snr_db=20, batch=1, batch_frames=4,
                          bits_per_frame=4, batch_bit_errors=1, batch_exact_frames=3)

    def open_run(self, rerun=False, **changes):
        return SweepResults(self.output, dict(self.protocol, **changes),
                            list(self.summary), list(self.batch), sources=[], rerun=rerun)

    def save(self, run):
        for index in (1, 2):
            run.record_batch(dict(self.batch, batch=index))
        run.commit(self.summary)

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.output.iterdir()}

    def test_changed_protocol_preserves_results(self):
        self.save(self.open_run())
        before = self.snapshot()
        for change in (dict(seed=42), dict(quick=False), dict(budget={"iterations": 12}),
                       dict(batch_size=8, n_batches=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.open_run(rerun=True, **change)
            self.assertEqual(before, self.snapshot())

    def test_matching_run_and_rerun(self):
        self.save(self.open_run())
        self.assertEqual(self.open_run().completed, {("", "demo", 20.0)})
        run = self.open_run(rerun=True)
        self.assertFalse(run.completed)
        self.save(run)
        for name, expected in [("summary.csv", 1), ("batch_details.csv", 2)]:
            with (self.output / name).open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), expected)

    def test_incomplete_batches_do_not_skip(self):
        self.save(self.open_run())
        path = self.output / "batch_details.csv"
        lines = path.read_bytes().splitlines(keepends=True)
        for records in (lines[:2], [lines[0], lines[1], lines[1]]):
            path.write_bytes(b"".join(records))
            run = self.open_run()
            self.assertFalse(run.completed)
            self.save(run)
            self.assertEqual(path.read_bytes(), b"".join(lines))

    def test_interrupted_rerun_does_not_replace_old_data(self):
        self.save(self.open_run())
        before = self.snapshot()
        run = self.open_run(rerun=True)
        run.record_batch(self.batch)
        with self.assertRaises(ValueError):
            run.commit(self.summary)
        self.assertEqual(before, self.snapshot())

    def test_orphan_results_require_a_new_directory(self):
        (self.output / "summary.csv").write_text("unverified", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.open_run()
        self.assertFalse((self.output / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
