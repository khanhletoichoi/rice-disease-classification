import tempfile
import unittest
from pathlib import Path
from app.demo_samples import discover_samples


class DemoSamplesTests(unittest.TestCase):
    def test_repo_samples(self):
        import json
        root = Path(__file__).resolve().parents[1]
        mapping = json.loads((root / "config/label_mapping.json").read_text(encoding="utf-8"))
        samples = discover_samples(root / "sample", mapping)
        self.assertEqual(set(samples), set(range(21)))
        self.assertTrue(all(path.is_file() for path in samples.values()))

    def test_filename_and_folder_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, filename in [("00-good", "00_01.jpg"), ("01-wrong", "00_01.jpg"),
                                     ("99-outside", "99_01.jpg"), ("01-good", "01_02.jpg")]:
                directory = root / folder
                directory.mkdir()
                (directory / filename).touch()
            self.assertEqual(set(discover_samples(root, {"a": 0, "b": 1})), {0})
            directory = root / "00-duplicate"
            directory.mkdir()
            (directory / "00_01.jpg").touch()
            with self.assertRaises(ValueError):
                discover_samples(root, {"a": 0, "b": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
