import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prism.cli import main
from prism.data import generate_benchmark
from prism.features import FEATURE_NAMES, AlignmentFeatures
from prism.pilot import pilot_sample, run_pilot


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.tickets, _ = generate_benchmark(100, 42)

    def test_feature_shape_and_empty_description_flag(self):
        extractor = AlignmentFeatures().fit(self.rows, self.tickets)
        values, names = extractor.transform(self.rows, self.tickets)
        self.assertEqual(values.shape, (300, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(values).all())
        empty, _ = extractor.transform([dict(self.rows[0], description="")], self.tickets)
        self.assertEqual(empty[0, names.index("missing_description")], 1.0)

    def test_vocabulary_fitted_on_training_only(self):
        rows = [dict(row) for row in self.rows]
        for row in rows:
            if row["split"] == "test":
                row["description"] = "heldoutonlytoken"
        extractor = AlignmentFeatures().fit(rows, self.tickets)
        self.assertNotIn("heldoutonlytoken", extractor.vectorizer.vocabulary_)

    def test_structural_features_follow_module(self):
        extractor = AlignmentFeatures().fit(self.rows, self.tickets)
        values, names = extractor.transform(self.rows, self.tickets)
        column = names.index("module_path_match")
        for row, value in zip(self.rows, values[:, column]):
            if row["misalignment_type"] == "unrelated":
                self.assertEqual(value, 0.0)
            if row["misalignment_type"] in ("none", "partial"):
                self.assertEqual(value, 1.0)


class PilotTests(unittest.TestCase):
    def test_pilot_uses_100_training_prs_per_difficulty(self):
        rows, tickets, _ = generate_benchmark(500, 42)
        sample = pilot_sample(rows)
        self.assertEqual(len(sample), 300)
        self.assertEqual({row["split"] for row in sample}, {"train"})
        result = run_pilot(rows, tickets)
        self.assertEqual([d["prs"] for d in result["by_difficulty"]], [100, 100, 100, 300])
        self.assertEqual(result, run_pilot(rows, tickets))
        vague = next(t for t in result["by_misalignment_type"] if t["misalignment_type"] == "vague")
        self.assertEqual(vague["mean_cosine"], 0.0)

    def test_pilot_rejects_too_small_benchmark(self):
        rows, tickets, _ = generate_benchmark(100, 42)
        with self.assertRaises(ValueError):
            run_pilot(rows, tickets)


class RunStateTests(unittest.TestCase):
    def test_interrupted_run_resumes_without_repeating_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder) / "run")
            main(["run-all", "--output", output, "--stop-after", "validate"])
            state = json.loads((Path(output) / "run_state.json").read_text())
            self.assertEqual(state["completed"], ["generate", "validate"])
            original = (Path(output) / "pull_requests.csv").read_bytes()
            main(["run-all", "--output", output, "--resume"])
            state = json.loads((Path(output) / "run_state.json").read_text())
            self.assertEqual(state["completed"], ["generate", "validate", "features", "pilot"])
            self.assertEqual(state["status"], "complete")
            self.assertEqual(original, (Path(output) / "pull_requests.csv").read_bytes())
            self.assertTrue((Path(output) / "pilot_results.json").is_file())

    def test_refuses_to_overwrite_and_checks_resume_config(self):
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder) / "run")
            main(["run-all", "--output", output, "--stop-after", "generate"])
            with self.assertRaises(SystemExit):
                main(["run-all", "--output", output])
            with self.assertRaises(SystemExit):
                main(["run-all", "--output", output, "--resume", "--seed", "7"])


if __name__ == "__main__":
    unittest.main()
