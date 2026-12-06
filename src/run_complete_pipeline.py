import sys
import time
from pathlib import Path
from build_notebook_02 import build_notebook_02
from build_notebook_03 import build_notebook_03
from kernel_runner import run_notebook_in_kernel

def main():
    print("=" * 80)
    print("EXECUTING COMPLETE PIPELINE VIA GENUINE FRESH JUPYTER KERNELS")
    print("=" * 80)

    # Step 1: Generate Notebook 02 Structure
    print("\n--- STEP 1: Building Notebook 02 Structure ---")
    build_notebook_02(execute=False)

    # Step 2: Execute Notebook 02 in a Fresh Jupyter Kernel
    print("\n--- STEP 2: Executing Notebook 02 in Fresh Jupyter IPython Kernel ---")
    t0 = time.time()
    run_notebook_in_kernel(Path("notebooks/02_Baseline_Model_Implementation.ipynb"), timeout=600)
    print(f"✓ Notebook 02 completed in {time.time() - t0:.2f}s")

    # Step 3: Validate Baseline Artifacts
    print("\n--- STEP 3: Validating Baseline Artifacts ---")
    baseline_metrics_path = Path("results/baseline_model_metrics.csv")
    if not baseline_metrics_path.exists():
        raise FileNotFoundError(f"Missing {baseline_metrics_path}")
    print(f"✓ Baseline metrics verified: {baseline_metrics_path}")

    # Step 4: Generate Notebook 03 Structure
    print("\n--- STEP 4: Building Notebook 03 Structure ---")
    build_notebook_03(execute=False)

    # Step 5: Execute Notebook 03 in a Fresh Jupyter Kernel
    print("\n--- STEP 5: Executing Notebook 03 in Fresh Jupyter IPython Kernel ---")
    t1 = time.time()
    run_notebook_in_kernel(Path("notebooks/03_Advanced_Model_Implementation.ipynb"), timeout=600)
    print(f"✓ Notebook 03 completed in {time.time() - t1:.2f}s")

    print("\n" + "=" * 80)
    print("ALL NOTEBOOKS EXECUTED CLEANLY VIA FRESH JUPYTER KERNELS!")
    print("=" * 80)

if __name__ == "__main__":
    main()
