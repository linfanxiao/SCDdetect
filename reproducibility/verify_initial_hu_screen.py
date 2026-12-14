"""Verify the six candidates using archived GEMMA association summaries."""
import csv
from pathlib import Path


def nominal_hits(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="	")
        return {row["rs"] for row in rows if float(row["p_lrt"]) < 0.01}


if __name__ == "__main__":
    data = Path(__file__).resolve().parent / "initial_screen"
    luanda = nominal_hits(data / "Luanda_initial_pc15.assoc.txt")
    bengo = nominal_hits(data / "Bengo_initial_pc15.assoc.txt")
    expected = set((data / "six_candidates_original.txt").read_text(encoding="utf-8").split())
    if len(expected) != 6 or luanda & bengo != expected:
        raise SystemExit("Initial screens do not reproduce the six archived candidates.")
    print("Luanda hits:", len(luanda), "| Bengo hits:", len(bengo))
    print("Shared candidates:", ", ".join(sorted(expected)))
