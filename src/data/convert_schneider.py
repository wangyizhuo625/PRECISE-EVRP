"""Convert Schneider (2014) EVRPTW whitespace text files to the JSON schema.

Usage:
    python -m src.data.convert_schneider --in data/evrptw_instances \\
        --out data/schneider_json
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.data.schema import Instance, Node, VehicleParams

# r104C5.txt / c101_21.txt / rc204C15.txt
_INSTANCE_RE = re.compile(
    r"^(?P<stem>[a-z]+\d+)(?P<tag>_21|C(?:5|10|15))\.txt$",
    re.IGNORECASE,
)
# Number inside slashes, e.g. "/60.63/"
_SLASH_NUM_RE = re.compile(r"/\s*([-+0-9.eE]+)\s*/")
_TRAILER_KEYS = {
    "Q": "battery_capacity",
    "C": "load_capacity",
    "r": "consumption_rate",
    "g": "inverse_recharge_rate",
    "v": "velocity",
}


def detect_tag(filename: str) -> str:
    """Return the canonical family tag: ``21`` or ``5C``/``10C``/``15C``."""
    match = _INSTANCE_RE.match(Path(filename).name)
    if match is None:
        raise ValueError(f"Unrecognised Schneider file name: {filename}")
    raw = match.group("tag").lstrip("_").upper()
    # File names use "C5" while the canonical family label is "5C".
    if raw.startswith("C"):
        raw = f"{raw[1:]}C"
    return raw


def parse_schneider(path: str | Path) -> Instance:
    """Parse one Schneider ``.txt`` instance into an :class:`Instance`."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    nodes: list[Node] = []
    trailer: dict[str, float] = {}

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if tokens[0].lower() == "stringid":
            # Column header row.
            continue
        if len(tokens) == 8 and tokens[1] in ("d", "f", "c"):
            nodes.append(
                Node(
                    id=tokens[0],
                    type=tokens[1],
                    x=float(tokens[2]),
                    y=float(tokens[3]),
                    demand=float(tokens[4]),
                    ready_time=float(tokens[5]),
                    due_date=float(tokens[6]),
                    service_time=float(tokens[7]),
                )
            )
            continue

        key = tokens[0]
        if key in _TRAILER_KEYS:
            num_match = _SLASH_NUM_RE.search(line)
            if num_match is None:
                raise ValueError(
                    f"Could not read trailer value for {key} in {path.name}"
                )
            trailer[_TRAILER_KEYS[key]] = float(num_match.group(1))

    missing = [k for k in _TRAILER_KEYS.values() if k not in trailer]
    if missing:
        raise ValueError(f"Missing trailer parameters in {path.name}: {missing}")
    if not nodes:
        raise ValueError(f"No location rows found in {path.name}")

    return Instance(
        name=path.stem,
        tag=detect_tag(path.name),
        nodes=nodes,
        vehicle=VehicleParams(**trailer),
    )


def convert_directory(in_dir: str | Path, out_dir: str | Path) -> list[Path]:
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for src in sorted(in_dir.iterdir()):
        if not src.is_file() or _INSTANCE_RE.match(src.name) is None:
            continue
        instance = parse_schneider(src)
        dest = out_dir / f"{src.stem}.json"
        instance.save_json(dest)
        written.append(dest)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="in_dir", required=True)
    parser.add_argument("--out", dest="out_dir", required=True)
    args = parser.parse_args()
    written = convert_directory(args.in_dir, args.out_dir)
    print(f"Converted {len(written)} instances to {args.out_dir}")


if __name__ == "__main__":
    main()
