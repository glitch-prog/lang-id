"""Run EDA in a fresh in-process IPython kernel inside a new Python process.

Run from the project root: python3 scripts/run_eda.py
This transport does not need local TCP ports or an existing Jupyter session.
"""
import argparse
import atexit
import asyncio
import hashlib
import io
import json
import os
import platform
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def formatted_data(data):
    return {mime: value.splitlines(keepends=True) if mime.startswith("text/") and isinstance(value, str) else value
            for mime, value in data.items()}


class RecordedStream(io.TextIOBase):
    def __init__(self, outputs, name):
        self.outputs, self.name = outputs, name

    def write(self, text):
        if text:
            if self.outputs and self.outputs[-1].get("name") == self.name:
                self.outputs[-1]["text"] += text
            else:
                self.outputs.append(dict(output_type="stream", name=self.name, text=text))
        return len(text)

    def flush(self):
        pass


def execute_cell(shell, source):
    from IPython.utils.capture import capture_output
    outputs = []
    with capture_output() as captured:
        # Record publication and stream events in their original order.
        def publish(data, metadata=None, **kwargs):
            outputs.append(dict(output_type="display_data", data=formatted_data(data), metadata=metadata or {}))
        shell.display_pub.publish = publish
        sys.stdout = RecordedStream(outputs, "stdout")
        sys.stderr = RecordedStream(outputs, "stderr")
        result = shell.run_cell(source, store_history=True)
    if not result.success:
        raise RuntimeError(f"Cell {result.execution_count} failed: {result.error_before_exec or result.error_in_exec}")
    # CapturingDisplayHook records any trailing-expression output separately.
    for rich in captured.outputs:
        outputs.append(dict(output_type="execute_result", data=formatted_data(rich.data),
                            metadata=rich.metadata, execution_count=result.execution_count))
    for output in outputs:
        if output["output_type"] == "stream":
            output["text"] = output["text"].splitlines(keepends=True)
    return outputs, result.execution_count


async def finish_io_tasks():
    pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


def run(notebook_path):
    notebook_path = notebook_path.resolve()
    original = notebook_path.read_bytes()
    notebook = json.loads(original)
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in code_cells:
        compile("".join(cell["source"]), cell.get("id", "notebook-cell"), "exec")
    # Protect every existing dataset artifact, including UMSAB JSONL and its
    # manifests. Newly generated outputs are allowed; existing files must stay
    # unchanged. Do not silently drop a source removed during execution.
    inputs = [path for path in (PROJECT_ROOT / "data").rglob("*")
              if path.is_file() and path.suffix in {".csv", ".jsonl", ".json", ".md", ".py"}]
    hashes = {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in inputs}
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    counts = []
    os.chdir(PROJECT_ROOT)
    with tempfile.TemporaryDirectory(prefix="lang-id-kernel-") as temporary:
        os.environ["IPYTHONDIR"] = str(Path(temporary) / "ipython")
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "lang_id_mpl")
        os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
        from IPython import get_ipython
        from ipykernel.inprocess.manager import InProcessKernelManager
        if get_ipython() is not None:
            raise RuntimeError("Run this script in a new Python process, outside an existing IPython session")
        manager = InProcessKernelManager()
        manager.start_kernel()
        try:
            shell = manager.kernel.shell
            shell.run_line_magic("matplotlib", "inline")
            for ordinal, cell in enumerate(code_cells, 1):
                outputs, execution_count = execute_cell(shell, "".join(cell["source"]))
                cell["outputs"], cell["execution_count"] = outputs, execution_count
                counts.append(execution_count)
                print(f"Executed {ordinal}/{len(code_cells)}: {cell.get('id', '')} ({time.monotonic() - start:.1f}s)", flush=True)
        finally:
            thread = manager.kernel.iopub_thread
            try:
                asyncio.run_coroutine_threadsafe(finish_io_tasks(), thread.io_loop.asyncio_loop).result(timeout=5)
            finally:
                manager.shutdown_kernel()
                # Close SQLite history before its temporary directory is removed.
                atexit.unregister(shell.atexit_operations)
                shell.atexit_operations()
    if counts != list(range(1, len(code_cells) + 1)):
        raise AssertionError("Unexpected kernel execution sequence")
    for relative, expected in hashes.items():
        if sha256(PROJECT_ROOT / relative) != expected:
            raise AssertionError(f"A data artifact changed during execution: {relative}")
    if notebook_path.read_bytes() != original:
        raise RuntimeError("Notebook changed during execution; refusing to overwrite it")
    notebook["metadata"]["language_info"]["version"] = platform.python_version()
    encoded = (json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode()
    pending = notebook_path.with_suffix(".ipynb.tmp")
    try:
        pending.write_bytes(encoded)
        pending.replace(notebook_path)
    finally:
        pending.unlink(missing_ok=True)
    report = dict(
        status="success", fresh_kernel=True, kernel_mode="ipykernel.inprocess in a fresh Python process",
        executed_cells=len(code_cells), errors=0, started_at_utc=started,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        duration_seconds=round(time.monotonic() - start, 2), python=platform.python_version(),
        notebook=str(notebook_path.relative_to(PROJECT_ROOT)), notebook_sha256=sha256(notebook_path),
        input_sha256=hashes, existing_data_artifacts_unchanged=True,
    )
    report_path = notebook_path.with_name(notebook_path.stem + "_run.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(f"Saved {notebook_path.name} and {report_path.name}; all {len(code_cells)} code cells passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=PROJECT_ROOT / "notebooks/01_eda.ipynb")
    run(parser.parse_args().notebook)
