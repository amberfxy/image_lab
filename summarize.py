"""Validate raw sample completeness before producing a measurement summary. No fabricated inputs."""
import csv  # Read the C++ raw samples.
import json  # Save machine-readable summary with precise scopes.
import math  # Reject NaN and non-positive measurements.
import statistics  # Median is robust to occasional shared-runtime noise.
import sys  # Paths and requested sample count come from the runner.
from collections import defaultdict  # Group only identical workloads.
from pathlib import Path  # Use explicit result locations.

def summarize(source, destination, samples=30):
    groups = defaultdict(list)  # Each workload/branch/variant/scope is separate.
    seen = set()  # Duplicate sample IDs must fail validation.
    with Path(source).open(newline="") as handle:  # Do not silently skip a broken CSV.
        for row in csv.DictReader(handle):  # Parse every raw observation.
            key = tuple(row[k] for k in ("width", "height", "tile_x", "tile_y", "suppress", "variant", "scope"))  # No aggregation across shapes.
            identity = key + (int(row["sample"]),)  # A sample ID is unique within its group.
            value = float(row["ms"])  # C++ outputs milliseconds.
            if identity in seen or not 0 <= identity[-1] < samples or not math.isfinite(value) or value <= 0:  # Catch incomplete/invalid evidence.
                raise ValueError(f"invalid/duplicate sample: {identity}")  # Fail rather than create a misleading chart.
            seen.add(identity)  # Record coverage.
            groups[key].append(value)  # Keep individual values for quantiles.
    expected = {(str(w),str(h),"16","16",str(branch),variant,scope) for w,h in [(1921,1081),(2048,2048),(4096,4096)] for branch in [0,1] for variant in ["baseline","fused"] for scope in ["resident_pipeline_and_tiles","reused_workspace_e2e"]}  # Match the actual C++ contract.
    if set(groups) != expected or any(len(v) != samples for v in groups.values()):  # Missing a branch or scope is not a valid run.
        raise ValueError("incomplete benchmark groups/samples")  # Leave raw files for diagnosis.
    rows = []  # Summary keeps all workloads distinct.
    for key, values in sorted(groups.items()):  # Stable order for reproducible JSON.
        ordered = sorted(values)  # Quantiles based on real observations.
        rows.append(dict(zip(("width","height","tile_x","tile_y","suppress","variant","scope"),key),samples=len(values),median_ms=statistics.median(values),p95_ms=ordered[math.ceil(.95*len(values))-1],min_ms=min(values),max_ms=max(values)))  # p95 uses nearest-rank; 30 is exploratory, not an SLA.
    comparisons = []  # A ratio of medians, never an average of unlike workloads.
    lookup = {(r["width"],r["height"],r["suppress"],r["scope"],r["variant"]):r for r in rows}  # Match version pairs.
    for w,h,branch,scope,variant in lookup:  # Visit only baseline entries to avoid duplicate comparisons.
        if variant != "baseline": continue  # Each pair appears once.
        base = lookup[(w,h,branch,scope,"baseline")]["median_ms"]  # Baseline measured median.
        fused = lookup[(w,h,branch,scope,"fused")]["median_ms"]  # Fused measured median.
        comparisons.append(dict(width=w,height=h,suppress=branch,scope=scope,baseline_median_ms=base,fused_median_ms=fused,baseline_over_fused=base/fused))  # Values below1 mean a slowdown and must be retained.
    result = dict(status="complete_raw_timing_samples",quantile="nearest-rank p95",sample_count=samples,groups=rows,comparisons=comparisons)  # GPU correctness status is separately required from runner log.
    Path(destination).write_text(json.dumps(result,indent=2)+"\n")  # Save alongside raw CSV, not instead of it.
    return result  # Notebook can show a readable comparison table.

if __name__ == "__main__":  # Also usable outside Colab.
    summarize(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 30)  # Strict default matches runner.
