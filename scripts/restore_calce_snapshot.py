"""Restore the formal CALCE snapshot from locally regenerated files."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "protocol"
SNAPSHOT_NAME = "calce_v1"


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def restore(processed, output):
    checksum_file = METADATA / "SHA256SUMS"
    snapshot_prefix = f"data/frozen/{SNAPSHOT_NAME}/"
    sources = {}
    for line in checksum_file.read_text(encoding="ascii").splitlines():
        expected, relative = line.split()
        if not relative.startswith(snapshot_prefix):
            continue
        name = Path(relative).name
        source_dir = METADATA if name in {"manifest.json", "protocol.json"} else processed
        source = source_dir / name
        if sha256(source) != expected:
            raise ValueError(f"{name} differs from the published CALCE snapshot checksum.")
        sources[name] = source
    if output.exists():
        files = {name: (output / name).is_file() and sha256(output / name) == sha256(source)
                 for name, source in sources.items()}
        if all(files.values()) and (output / "SHA256SUMS").is_file():
            if (output / "SHA256SUMS").read_bytes() == checksum_file.read_bytes():
                print("Existing snapshot matches the published checksums.")
                return
        raise FileExistsError("The destination contains a different snapshot. Use a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".calce-restore-", dir=output.parent) as temp:
        staged = Path(temp) / SNAPSHOT_NAME
        staged.mkdir()
        for name, source in sources.items():
            copyfile(source, staged / name)
        copyfile(checksum_file, staged / "SHA256SUMS")
        staged.rename(output)
    print(f"Restored and verified {len(sources)} snapshot files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed/calce")
    parser.add_argument("--output", type=Path, default=ROOT / "data/frozen" / SNAPSHOT_NAME)
    args = parser.parse_args()
    restore(args.processed, args.output)


if __name__ == "__main__":
    main()
