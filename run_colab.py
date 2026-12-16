"""Run in a Colab NVIDIA GPU runtime; preserves logs, source hashes, raw timings, and environment."""
import datetime  # UTC timestamp distinguishes runs.
import hashlib  # Bind results to exact source bytes.
import json  # Metadata and summary are machine readable.
import platform  # Record host/runtime context.
import shutil  # Locate toolkit and package result files.
import subprocess  # Run nvcc and the actual executable; nonzero exits fail.
from pathlib import Path  # No dependency on a particular Colab drive mount.
from summarize import summarize  # Strict completeness checks, not invented sample fallback.

root = Path(__file__).resolve().parent  # Source directory created by the notebook.
run = root / "results" / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")  # Never overwrite a prior run.
run.mkdir(parents=True)  # Store incomplete failures as evidence too.
metadata = dict(status="started",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),samples_per_group=30,sources={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ["image_lab.cu","run_colab.py","summarize.py"]})  # No GPU performance claims yet.

def command(args, name):
    result = subprocess.run(args,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)  # Capture errors with stdout.
    (run/name).write_text(result.stdout)  # Keep complete compiler/device/test output.
    print(result.stdout,flush=True)  # Also visible in the Colab cell.
    result.check_returncode()  # Stop if tests or compilation fail.
    return result.stdout  # Use the same captured text in metadata.

try:
    if not shutil.which("nvcc") or not shutil.which("nvidia-smi"):  # CPU runtimes cannot execute this experiment.
        raise RuntimeError("Choose a Colab NVIDIA GPU runtime, reconnect, then rerun. nvcc and nvidia-smi are required.")  # Do not fabricate a CPU fallback benchmark.
    metadata["nvidia_smi"] = command(["nvidia-smi"],"nvidia-smi.txt")  # GPU model, driver, utilization and device memory snapshot.
    metadata["nvcc"] = command(["nvcc","--version"],"nvcc-version.txt")  # Runtime/toolkit version is part of provenance.
    capability = subprocess.check_output(["nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader"],text=True).splitlines()[0].strip().replace(".","")  # Target the actual first NVIDIA device.
    if not capability.isdigit(): raise RuntimeError("Cannot determine GPU compute capability")  # Avoid assuming every Colab GPU is a T4.
    build = ["nvcc","-std=c++17","-O3","-lineinfo","--fmad=false",f"-arch=sm_{capability}","image_lab.cu","-o",str(run/"image_lab")]  # No fast-math; same flags for both versions.
    metadata["compile_command"] = build  # Exact compiler flags are inspectable.
    command(build,"compile.log")  # No results emitted if nvcc fails.
    command([str(run/"image_lab"),"30",str(run/"samples.csv")],"run.log")  # Runs tests before and after measurements.
    result = summarize(run/"samples.csv",run/"summary.json",30)  # Require all720 raw samples.
    metadata["status"] = "gpu_tests_and_benchmark_passed"  # Set only after successful subprocess and CSV validation.
    for row in result["comparisons"]: print(row)  # Report slowdowns honestly too.
except Exception as error:
    metadata["status"] = "failed"  # Incomplete data cannot be presented as a result.
    metadata["error"] = str(error)  # Retain actionable failure reason.
    raise  # Notebook cell must visibly fail.
finally:
    (run/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")  # Always preserve attempt state.
    for name in ["image_lab.cu","run_colab.py","summarize.py"]: shutil.copy2(root/name,run/name)  # Bundle exact runnable source with results.
    archive = shutil.make_archive(str(run),"zip",root_dir=run)  # Includes logs, CSV, summary, binary and source.
    print("RESULT_ARCHIVE:",archive,flush=True)  # Download this file and return it for PPT backup slides.
