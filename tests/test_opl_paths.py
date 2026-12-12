from pathlib import Path
import tempfile
import unittest

from agent_old_photo.runtime_paths import (
    adopt_legacy_workspace_dir,
    default_workspace_dir,
    legacy_workspace_dir,
)


class OPLPathsAdoptionTests(unittest.TestCase):
    def test_adopt_legacy_workspace_dir_migrates_losslessly_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            self.assertIsNone(adopt_legacy_workspace_dir(home=home, env={}, platform="darwin"))
            canonical = default_workspace_dir(home=home, env={}, platform="darwin")
            self.assertEqual(
                canonical,
                home / "Library" / "Application Support" / "OPL" / "data" / "opl-photo-restore",
            )
            self.assertFalse(canonical.exists())

            legacy = legacy_workspace_dir(home=home, env={}, platform="darwin")
            weight = legacy / "models" / "docaligner" / "fastvit.onnx"
            weight.parent.mkdir(parents=True, exist_ok=True)
            weight.write_bytes(b"onnx-weights-payload")

            receipt = adopt_legacy_workspace_dir(home=home, env={}, platform="darwin")
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt["slug"], "opl-photo-restore")
            self.assertEqual(receipt["migrated_bytes"], len(b"onnx-weights-payload"))
            self.assertFalse(legacy.exists())
            self.assertEqual(
                (canonical / "models" / "docaligner" / "fastvit.onnx").read_bytes(),
                b"onnx-weights-payload",
            )
            self.assertEqual(adopt_legacy_workspace_dir(home=home, env={}, platform="darwin"), receipt)

    def test_adopt_legacy_workspace_dir_deduplicates_identical_and_withholds_receipt_on_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            canonical = default_workspace_dir(home=home, env={}, platform="darwin")
            legacy = legacy_workspace_dir(home=home, env={}, platform="darwin")
            canonical.mkdir(parents=True, exist_ok=True)
            legacy.mkdir(parents=True, exist_ok=True)

            (legacy / "same.bin").write_bytes(b"identical-bytes")
            (canonical / "same.bin").write_bytes(b"identical-bytes")
            (legacy / "conflict.json").write_text('{"v": "legacy"}', encoding="utf-8")
            (canonical / "conflict.json").write_text('{"v": "canonical"}', encoding="utf-8")
            (legacy / "unique.bin").write_bytes(b"only-in-legacy")

            first = adopt_legacy_workspace_dir(home=home, env={}, platform="darwin")
            self.assertIsNone(first)
            self.assertFalse((canonical / "migration-receipt.json").exists())
            self.assertTrue((canonical / "migration-conflict.json").is_file())
            self.assertFalse((legacy / "same.bin").exists())
            self.assertEqual((canonical / "unique.bin").read_bytes(), b"only-in-legacy")
            self.assertEqual((legacy / "conflict.json").read_text(encoding="utf-8"), '{"v": "legacy"}')
            self.assertEqual((canonical / "conflict.json").read_text(encoding="utf-8"), '{"v": "canonical"}')

            # Resolve conflict by aligning bytes; second run drains legacy and seals migration-receipt.json
            (legacy / "conflict.json").write_text('{"v": "canonical"}', encoding="utf-8")
            second = adopt_legacy_workspace_dir(home=home, env={}, platform="darwin")
            self.assertIsNotNone(second)
            self.assertFalse(legacy.exists())
            self.assertFalse((canonical / "migration-conflict.json").exists())
            self.assertTrue((canonical / "migration-receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
