"""Run notebooks in separate IPython processes and save their outputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager


def execute(path: Path):
    notebook = nbformat.read(path, as_version=4)
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            cell.execution_count = None
            message_id = client.execute(cell.source, store_history=True)
            failed = False
            while True:
                message = client.get_iopub_msg(timeout=180)
                if message.get("parent_header", {}).get("msg_id") != message_id:
                    continue
                kind, content = message["msg_type"], message["content"]
                if kind == "execute_input":
                    cell.execution_count = content["execution_count"]
                elif kind in {"stream", "display_data", "execute_result", "error"}:
                    allowed = {
                        "stream": {"name", "text"},
                        "display_data": {"data", "metadata"},
                        "execute_result": {"data", "metadata", "execution_count"},
                        "error": {"ename", "evalue", "traceback"},
                    }[kind]
                    cell.outputs.append(nbformat.v4.new_output(
                        kind, **{k: v for k, v in content.items() if k in allowed}
                    ))
                    failed = failed or kind == "error"
                elif kind == "status" and content["execution_state"] == "idle":
                    break
            reply = client.get_shell_msg(timeout=10)
            failed = failed or reply["content"].get("status") == "error"
            if failed:
                raise RuntimeError(f"{path.name}: cell {index + 1} failed; source notebook not overwritten")
            print(f"{path.name}: cell {index + 1} completed", flush=True)
        notebook.metadata.pop("execution", None)
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if args.notebook:
        execute(args.notebook.resolve())
    else:
        for name in ("01_training.ipynb", "02_pipeline.ipynb"):
            subprocess.run([sys.executable, __file__, "--notebook", str(root / name)], check=True)


if __name__ == "__main__":
    main()
