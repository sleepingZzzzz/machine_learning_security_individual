"""Offline regression checks for dataset preservation and frozen restoration."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("prep", Path(__file__).resolve().parents[1] / "datasets/download.py")
prep = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prep
spec.loader.exec_module(prep)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def run_dev(self, *extra, cifar_error=None):
        root = self.base / "legacy"
        root.mkdir(exist_ok=True)
        (root / "LOC_val_solution.csv").write_text("fixture")
        argv = ["download.py", "--root", str(root), "--from-local-val", str(self.base),
                "--per-class", "1", *extra]
        with patch.object(sys, "argv", argv), \
                patch.object(prep, "read_synset_mapping", return_value={"n00000001": 0}), \
                patch.object(prep, "read_loc_val_solution", return_value=[("new", "n00000001")]), \
                patch.object(prep, "populate_from_local_val", return_value=(1, 0, [])), \
                patch.object(prep, "download_cifar10", side_effect=cifar_error), \
                contextlib.redirect_stdout(io.StringIO()):
            return prep.main()

    def test_conflicting_index_stops_before_image_changes(self):
        root = self.base / "legacy"
        (root / "data").mkdir(parents=True)
        sentinel = root / "data/old.JPEG"
        sentinel.write_bytes(b"historical")
        loose = root / "ILSVRC2012_val_00000001.JPEG"
        loose.write_bytes(b"do not move")
        index = root / "indices_1_seed42.csv"
        prep.write_indices_csv([prep.Sample("old", "n00000001", 0)], index)
        before = index.read_bytes()
        with self.assertRaisesRegex(ValueError, "historical index"):
            self.run_dev("--clean", "--skip-cifar10")
        self.assertEqual(index.read_bytes(), before)
        self.assertTrue(sentinel.exists() and loose.exists())
        self.assertFalse((root / "data" / loose.name).exists())
        self.assertFalse((root / "download_manifest.json").exists())

    def test_keep_images_default_and_cleanup_opt_in(self):
        root = self.base / "legacy"
        (root / "data").mkdir(parents=True)
        old = root / "data/old.JPEG"
        old.write_bytes(b"fixture")
        self.assertEqual(self.run_dev("--skip-cifar10"), 0)
        self.assertTrue(old.exists())
        index = root / "indices_1_seed42.csv"
        stamp = index.stat().st_mtime_ns
        previous = (root / "download_manifest.json").read_bytes()
        self.assertEqual(self.run_dev("--clean", "--skip-cifar10"), 0)
        self.assertFalse(old.exists())
        self.assertEqual(index.stat().st_mtime_ns, stamp)
        self.assertEqual((root / "download_manifest.json").read_bytes(), previous)
        self.assertTrue((root / "download_manifest_1.json").exists())

    def test_cifar_failure_is_recorded_and_nonzero(self):
        self.assertEqual(self.run_dev(cifar_error=RuntimeError("fixture failure")), 2)
        record = json.loads((self.base / "legacy/download_manifest.json").read_text())
        self.assertEqual(record["cifar10"], {"status": "failed", "error": "fixture failure"})

    def make_snapshot(self):
        snapshot = self.base / "snapshot"
        source = self.base / "source"
        snapshot.mkdir(); source.mkdir()
        rows = [prep.Sample(f"ILSVRC2012_val_{i+1:08d}", f"n{i:08d}", i) for i in range(1000)]
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["image_id", "wnid", "class_idx"])
        writer.writerows((r.image_id, r.wnid, r.class_idx) for r in rows)
        canonical = buffer.getvalue().encode()
        prep.write_indices_csv(rows, snapshot / "selected_indices.csv")
        hashes = {}
        for row in rows:
            # Test copying and fingerprints; these are not JPEG decoding fixtures.
            content = row.image_id.encode()
            (source / (row.image_id + ".JPEG")).write_bytes(content)
            hashes[row.image_id] = hashlib.sha256(content).hexdigest()
        excluded = b"ILSVRC2012_val_00002000\n"
        (snapshot / "excluded_ids.txt").write_bytes(excluded)
        manifest = dict(dataset="imagenet", split="holdout", n_samples=1000, num_classes=1000,
                        per_class=1, indices_sha256=hashlib.sha256(canonical).hexdigest(),
                        excluded_ids_sha256=hashlib.sha256(excluded).hexdigest(),
                        excluded_count=1, image_sha256=hashes)
        (snapshot / "split_manifest.json").write_text(json.dumps(manifest))
        (snapshot / "status.json").write_text('{"status":"completed"}')
        return snapshot, source, canonical

    def test_restore_frozen_set_idempotently_without_legacy(self):
        snapshot, source, canonical = self.make_snapshot()
        out = self.base / "restored"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(prep.restore_holdout(snapshot, out, source), 0)
            before = (out / "split_manifest.json").read_bytes()
            self.assertEqual(prep.restore_holdout(snapshot, out, source), 0)
        self.assertEqual((out / "indices.csv").read_bytes(), canonical)
        self.assertEqual((out / "split_manifest.json").read_bytes(), before)
        self.assertEqual(len(list((out / "data").glob("*.JPEG"))), 1000)
        (out / "data/ILSVRC2012_val_00000001.JPEG").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "different JPEG"):
            prep.restore_holdout(snapshot, out, source)

    def test_missing_source_or_changed_exclusion_fails_before_write(self):
        snapshot, source, _ = self.make_snapshot()
        out = self.base / "restored"
        (source / "ILSVRC2012_val_00001000.JPEG").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or different JPEG"):
            prep.restore_holdout(snapshot, out, source)
        self.assertFalse(out.exists())
        (snapshot / "excluded_ids.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "integrity"):
            prep.restore_holdout(snapshot, out, source)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
