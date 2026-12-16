"""Parser tests use synthetic fixtures only; they are not GPU results and are never delivered as measurements."""
import csv  # Generate temporary evidence-format fixtures.
import json  # Check the derived comparison count.
import tempfile  # Fixtures stay outside the deliverable results directory.
import unittest  # Standard library test runner.
from pathlib import Path  # Temporary files have explicit locations.
from summarize import summarize  # Exercise the actual parser shipped to Colab.

class SummaryChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()  # Every test starts with isolated fixtures.
        self.root = Path(self.temp.name)  # No fake CSV is saved as a user measurement.
        self.rows = []  # Full valid coverage, five samples per group for a fast parser test.
        for w,h in [(1921,1081),(2048,2048),(4096,4096)]:  # Match benchmark workloads.
            for branch in [0,1]:  # Both preprocessing branches.
                for variant in ["baseline","fused"]:  # Both kernel implementations.
                    for scope in ["resident_pipeline_and_tiles","reused_workspace_e2e"]:  # Keep timing scopes separate.
                        for sample in range(5):  # Minimum supported sample count.
                            self.rows.append([w,h,16,16,branch,variant,scope,sample,1.0 if variant=="baseline" else 2.0])  # Deliberate fused slowdown tests honest ratios.
    def tearDown(self):
        self.temp.cleanup()  # Remove all synthetic fixtures.
    def run_parser(self):
        source = self.root/"synthetic_fixture.csv"  # Name explicitly states this is not a benchmark.
        with source.open("w",newline="") as handle:  # Standard CSV representation.
            writer = csv.writer(handle)  # Avoid ad hoc delimiter parsing.
            writer.writerow(["width","height","tile_x","tile_y","suppress","variant","scope","sample","ms"])  # Same schema as C++.
            writer.writerows(self.rows)  # Write the current test mutation.
        return summarize(source,self.root/"summary.json",5)  # Require exactly five samples per group.
    def test_complete_and_slowdown(self):
        result = self.run_parser()  # Valid fixture should pass.
        self.assertEqual(len(result["groups"]),24)  # 3 shapes*2 branches*2 variants*2 scopes.
        self.assertEqual(len(result["comparisons"]),12)  # One ratio per matched version pair.
        self.assertTrue(all(r["baseline_over_fused"]==0.5 for r in result["comparisons"]))  # Must retain slowdowns rather than clamp to a speedup.
    def test_missing_sample(self):
        self.rows.pop()  # Simulate an interrupted run.
        with self.assertRaises(ValueError): self.run_parser()  # Incomplete evidence cannot become a valid summary.
    def test_duplicate(self):
        self.rows.append(self.rows[0])  # Same group and sample ID twice.
        with self.assertRaises(ValueError): self.run_parser()  # Duplicate evidence must fail.
    def test_nonfinite(self):
        self.rows[0][-1] = "nan"  # Bad timer or corrupt CSV.
        with self.assertRaises(ValueError): self.run_parser()  # NaN is not a valid latency.
    def test_unexpected_scope(self):
        self.rows[0][6] = "unknown_scope"  # Prevent mixing incompatible timing definitions.
        with self.assertRaises(ValueError): self.run_parser()  # Unknown group must fail.
    def test_nonpositive(self):
        self.rows[0][-1] = 0  # No meaningful zero-duration measurements.
        with self.assertRaises(ValueError): self.run_parser()  # Reject silently rounded or broken timing.

if __name__ == "__main__": unittest.main()  # Test fixtures are never claimed as GPU execution.
