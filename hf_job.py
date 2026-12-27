# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub==2.8.0"]
# ///
"""Run Ideogram 4.6 on Hugging Face Jobs with one H200 by default."""

import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from huggingface_hub import HfApi

from run import MODEL, file_arguments, parse_args

ROOT = Path(__file__).resolve().parent
COMMAND = """set -eu
cd /work
python -m pip install --quiet uv==0.14.0
uv pip install --system -r requirements.txt
exec python -Bu run.py "$@"
"""


def main():
    parser = file_arguments()
    parser.add_argument(
        "--flavor",
        choices=("h200", "rtx-pro-6000"),
        default="h200",
        help="Use H200 for FlashAttention-4 (default) or RTX PRO 6000 for PyTorch SDPA.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview the job locally without uploading or submitting.")
    options = parse_args(parser, description=__doc__)
    # Forward inference flags verbatim, replacing local paths with paths on the job volume.
    _, arguments = parser.parse_known_args()

    with tempfile.TemporaryDirectory() as directory:
        staging = Path(directory)
        for name in ("run.py", "optimize.py", "requirements.txt"):
            shutil.copyfile(ROOT / name, staging / name)
        if options.reference:
            arguments.append("--reference")
            for index, path in enumerate(options.reference):
                if path == "-":
                    arguments.append("-")
                else:
                    name = f"reference-{index}{Path(path).suffix}"
                    shutil.copyfile(path, staging / name)
                    arguments.append(name)

        command = ["hf", "jobs", "run", "--name", "ideogram46", "--flavor", options.flavor]
        command.extend(["--timeout", "15m", "--secrets", "HF_TOKEN"])
        if options.dry_run:
            command.append("--dry-run")
            source = directory
        else:
            api = HfApi()
            api.auth_check(repo_id=MODEL)
            volume = api.sync_job_volume(staging, "/work", remote_name=f"ideogram46-{uuid4().hex}", read_only=False)
            source = f"hf://buckets/{volume.source}/{volume.path}"
            print(f"Job outputs: {source}/outputs", flush=True)

        command.extend(["--volume", f"{source}:/work:rw", "python:3.11-bookworm"])
        subprocess.run([*command, "bash", "-c", COMMAND, "job", *arguments], check=True)
        if not options.dry_run:
            api.sync_bucket(f"{source}/outputs", str(options.output_dir))
            print(f"Downloaded images to {options.output_dir}")


if __name__ == "__main__":
    main()
