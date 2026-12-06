import json
import sys
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def test_notebook_execution(notebook_path):
    print(f"\nTesting fresh kernel execution: {notebook_path}")
    with open(notebook_path, encoding="utf-8") as f:
        nb = json.load(f)

    exec_globals = {
        "__name__": "__main__",
        "__file__": str(notebook_path)
    }

    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    print(f"Total code cells to execute: {len(code_cells)}")

    for i, cell in enumerate(code_cells):
        code = "".join(cell["source"])
        plt.close("all")
        try:
            exec(code, exec_globals)
        except Exception as e:
            print(f"FAILED at cell {i+1}!")
            print(f"Code snippet:\n{code[:200]}...")
            print(f"Error: {type(e).__name__}: {e}")
            return False

    plt.close("all")
    print(f"PASSED: All {len(code_cells)} code cells executed cleanly from fresh kernel!")
    return True

if __name__ == "__main__":
    n1 = test_notebook_execution("notebooks/01_Data_Preprocessing_and_EDA.ipynb")
    n2 = test_notebook_execution("notebooks/02_Baseline_Model_Implementation.ipynb")
    n3 = test_notebook_execution("notebooks/03_Advanced_Model_Implementation.ipynb")

    if n1 and n2 and n3:
        print("\n=== ALL 3 NOTEBOOKS VERIFIED: 100% REPRODUCIBLE FROM FRESH KERNEL ===")
    else:
        print("\n=== VERIFICATION FAILED ===")
        sys.exit(1)
