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


if __name__ == "__main__":
    unittest.main()
