"""Restore the original T1/T2 notebook with every saved output."""

import argparse
import hashlib
import zlib
from pathlib import Path


NOTEBOOK_SHA256 = "96b564820e5fcd662f3922fa34c9431f8fa81f24d518921fbfd7145c23772a2c"


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "notebooks/T2/T1_Video_Pipeline.ipynb")
    args = parser.parse_args()
    parts = root / "data/T2/notebook_parts"
    compressed = b"".join((parts / f"part-{index:02}.bin").read_bytes() for index in range(1, 14))
    notebook = zlib.decompress(compressed)
    if hashlib.sha256(notebook).hexdigest() != NOTEBOOK_SHA256:
        raise ValueError("The reconstructed notebook does not match the supplied original")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("xb") as target:
            target.write(notebook)
    except FileExistsError:
        if args.output.read_bytes() != notebook:
            raise
    print(args.output)


if __name__ == "__main__":
    main()
