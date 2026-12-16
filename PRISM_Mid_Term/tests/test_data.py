import random
import tempfile
import unittest
from pathlib import Path

from prism.data import (
    RISK_FEATURES, SPLITS, generate_benchmark, load_benchmark, parse_files,
    tokens, validate_benchmark, vary_synonyms, write_benchmark,
)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.tickets, cls.audit = generate_benchmark(100, 42)

    def test_seed_reproducibility(self):
        self.assertEqual((self.rows, self.tickets, self.audit), generate_benchmark(100, 42))
        self.assertNotEqual(self.rows, generate_benchmark(100, 123)[0])

    def test_paraphrase_and_synonym_variation(self):
        groups = {}
        for row in self.rows:
            if row["split"] == "train" and row["difficulty"] == "easy":
                groups.setdefault(row["group_id"], set()).add(row["title"])
        self.assertGreaterEqual(max(map(len, groups.values())), 2)
        self.assertNotEqual(vary_synonyms("preserve existing behavior", random.Random(1)),
                            vary_synonyms("preserve existing behavior", random.Random(2)))

    def test_class_support_and_chronology(self):
        for split in SPLITS:
            subset = [row for row in self.rows if row["split"] == split]
            for label in ("is_aligned", "is_high_risk"):
                self.assertEqual({row[label] for row in subset}, {0, 1})
        for left, right in zip(SPLITS, SPLITS[1:]):
            self.assertLess(max(r["created_date"] for r in self.rows if r["split"] == left),
                            min(r["created_date"] for r in self.rows if r["split"] == right))

    def test_task_groups_are_disjoint_across_partitions(self):
        seen = {}
        for row in self.rows:
            self.assertEqual(seen.setdefault(row["group_id"], row["split"]), row["split"])

    def test_hidden_variables_are_not_features(self):
        self.assertTrue(all(set(RISK_FEATURES) <= set(row) for row in self.rows))
        for row in self.rows:
            self.assertFalse([key for key in row if key.startswith(("latent_", "clean_"))
                              or key == "risk_probability"])
        self.assertTrue(all(0 < item["risk_probability"] < 1 for item in self.audit))

    def test_file_schema_and_identifiers(self):
        self.assertEqual(parse_files('["src/auth/main.py"]'), ["src/auth/main.py"])
        for malformed in ('{"path": "a"}', '[42]', 'invalid'):
            with self.assertRaises(ValueError):
                parse_files(malformed)
        self.assertEqual(tokens("PROJ-123 Fix auth PR-12"), ["fix", "auth"])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as output:
            write_benchmark(output, self.rows, self.tickets, self.audit, {"seed": 42})
            self.assertEqual(load_benchmark(output), (self.rows, self.tickets, self.audit))

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            generate_benchmark(10)
        bad = [dict(row) for row in self.rows]
        bad[0]["risk_probability"] = 0.7
        with self.assertRaisesRegex(ValueError, "leaked"):
            validate_benchmark(bad, self.tickets, self.audit)

    def test_fingerprint_detects_modified_inputs(self):
        with tempfile.TemporaryDirectory() as output:
            write_benchmark(output, self.rows, self.tickets, self.audit, {"seed": 42})
            path = Path(output) / "pull_requests.csv"
            path.write_text(path.read_text().replace("Maintenance", "Changed title", 1))
            with self.assertRaisesRegex(ValueError, "hash"):
                load_benchmark(output)


if __name__ == "__main__":
    unittest.main()
