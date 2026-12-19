import json
import tempfile
import unittest
from pathlib import Path
from app.evaluation_artifacts import read_latency, read_selective
from app.evaluate_selective import Observation, summarize


class EvaluationArtifactsTests(unittest.TestCase):
    def test_latency_matches_run(self):
        root = Path(__file__).resolve().parents[1] / "results"
        rows, meta = read_latency(root, [root / "cnn/baseline", root / "mobilenetv2/aug",
                                        root / "resnet18/finetune-20261210T162516405498Z",
                                        root / "mobilenetv2/aug-weighted"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(meta["batch_size"], 1)
        resnet = next(r for r in rows if r["model"] == "resnet18")
        self.assertAlmostEqual(resnet["median_ms"], 82.8069, places=4)

    def test_missing_and_mismatched_selective(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resnet18" / "run"
            (path / "selective").mkdir(parents=True)
            config = {"dataset_revision": "rev"}
            metrics = {"num_samples": 2}
            self.assertIsNone(read_selective(path, config, metrics))
            protocol = {"model_name": "resnet18", "best_epoch": 7, "dataset_revision": "rev",
                        "selected_threshold": .7}
            observations = [Observation(0, 0, .95, True), Observation(1, 0, .6, True)]
            test = {policy: summarize(observations, policy, .7)
                    for policy in ("baseline", "quality_only", "quality_confidence")}
            def write(name, payload):
                (path / name).write_text(json.dumps(payload), encoding="utf-8")
            write("validation_metrics.json", {"best_epoch": 7})
            write("selective/protocol.json", protocol)
            write("selective/metrics.json", {"test": test})
            result = read_selective(path, config, metrics)
            self.assertIsNotNone(result)
            self.assertEqual(result[1][-1]["accepted"], 1)
            self.assertIsNone(read_selective(path, config, {"num_samples": 3}))
            write("selective/protocol.json", {**protocol, "best_epoch": 8})
            self.assertIsNone(read_selective(path, config, metrics))


if __name__ == "__main__":
    unittest.main(verbosity=2)
