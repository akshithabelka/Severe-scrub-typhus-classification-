import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/01_Data_Preprocessing_and_EDA.ipynb")

def build_and_run(blocks):
    """
    blocks is a list of tuples: (md_text, code_text)
    """
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    
    for md_text, code_text in blocks:
        if md_text:
            cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in md_text.split("\n")]
            })
        if code_text:
            cells.append({
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [line + "\n" for line in code_text.split("\n")]
            })
            
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": sys.version.split()[0]
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    # Now execute all code cells sequentially
    exec_globals = {
        "__name__": "__main__",
        "__file__": str(NOTEBOOK_PATH.resolve())
    }
    
    execution_count = 1
    last_block_output = ""

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        source_code = "".join(cell["source"])
        cell["execution_count"] = execution_count
        cell["outputs"] = []

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        plt.close("all")

        try:
            exec(source_code, exec_globals)
        except Exception as e:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            err_msg = f"{type(e).__name__}: {e}"
            print(f"Error executing cell {idx+1} (execution_count {execution_count}): {err_msg}", file=sys.stderr)
            cell["outputs"].append({
                "output_type": "error",
                "ename": type(e).__name__,
                "evalue": str(e),
                "traceback": [err_msg]
            })
            with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
                json.dump(nb, f, indent=1)
            raise e
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        out_text = stdout_capture.getvalue()
        err_text = stderr_capture.getvalue()

        if out_text:
            cell["outputs"].append({
                "output_type": "stream",
                "name": "stdout",
                "text": [line + "\n" for line in out_text.split("\n") if line or out_text.endswith("\n")]
            })

        if err_text:
            cell["outputs"].append({
                "output_type": "stream",
                "name": "stderr",
                "text": [line + "\n" for line in err_text.split("\n") if line or err_text.endswith("\n")]
            })

        figs = [plt.figure(n) for n in plt.get_fignums()]
        for fig in figs:
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=100)
            img_buf.seek(0)
            img_b64 = base64.b64encode(img_buf.read()).decode("utf-8")
            cell["outputs"].append({
                "output_type": "display_data",
                "data": {
                    "image/png": img_b64,
                    "text/plain": ["<Figure size ...>"]
                },
                "metadata": {}
            })
        plt.close("all")

        execution_count += 1
        last_block_output = out_text

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Execution complete. Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")
    return last_block_output
