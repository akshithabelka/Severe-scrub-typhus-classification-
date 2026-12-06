import sys
import os
import json
import time
from pathlib import Path
from jupyter_client import KernelManager

def run_notebook_in_kernel(notebook_path, timeout=600):
    print(f"\n=======================================================")
    print(f"Executing notebook via actual Jupyter Kernel: {notebook_path}")
    print(f"=======================================================")

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    km = KernelManager(kernel_name="python3")
    km.start_kernel()
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)
    print("✓ Jupyter IPython kernel started and ready over ZeroMQ channels.")

    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    print(f"Total code cells to execute: {len(code_cells)}")

    execution_count = 1
    t_start = time.time()

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        source_code = "".join(cell.get("source", []))
        cell["execution_count"] = execution_count
        cell["outputs"] = []

        print(f"Executing code cell {execution_count}/{len(code_cells)}...")
        t0 = time.time()
        msg_id = kc.execute(source_code)

        # Collect outputs until idle
        while True:
            try:
                msg = kc.get_iopub_msg(timeout=timeout)
            except Exception as e:
                print(f"Timeout waiting for cell {execution_count}: {e}")
                km.shutdown_kernel(now=True)
                raise e

            if msg["parent_header"].get("msg_id") != msg_id:
                continue

            msg_type = msg["msg_type"]
            content = msg["content"]

            if msg_type == "status":
                if content["execution_state"] == "idle":
                    break
            elif msg_type == "stream":
                stream_text = content["text"]
                cell["outputs"].append({
                    "output_type": "stream",
                    "name": content["name"],
                    "text": [line + "\n" for line in stream_text.split("\n") if line or stream_text.endswith("\n")]
                })
                # Also echo briefly to console
                for line in stream_text.strip().split("\n"):
                    if line:
                        print(f"  [stdout] {line}")
            elif msg_type in ("display_data", "execute_result"):
                cell["outputs"].append({
                    "output_type": msg_type,
                    "data": content["data"],
                    "metadata": content.get("metadata", {})
                })
                if "image/png" in content["data"]:
                    print("  [display_data] Captured PNG figure.")
            elif msg_type == "error":
                cell["outputs"].append({
                    "output_type": "error",
                    "ename": content["ename"],
                    "evalue": content["evalue"],
                    "traceback": content["traceback"]
                })
                print(f"ERROR in cell {execution_count}: {content['ename']}: {content['evalue']}", file=sys.stderr)
                km.shutdown_kernel(now=True)
                with open(notebook_path, "w", encoding="utf-8") as f:
                    json.dump(nb, f, indent=1)
                raise RuntimeError(f"Cell execution failed: {content['ename']}: {content['evalue']}")

        dt = time.time() - t0
        print(f"✓ Cell {execution_count} completed in {dt:.2f}s")
        execution_count += 1

    kc.stop_channels()
    km.shutdown_kernel(now=True)
    total_time = time.time() - t_start
    print(f"✓ All cells finished successfully in {total_time:.2f}s!")

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"✓ Saved updated notebook to {notebook_path}\n")
    return True

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_notebook_in_kernel(sys.argv[1])
    else:
        print("Usage: python src/kernel_runner.py <notebook_path>")
