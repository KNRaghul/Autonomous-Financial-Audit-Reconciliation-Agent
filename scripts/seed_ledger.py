"""Generate the deterministic ledger DB and planted invoices.

Usage: uv run python scripts/seed_ledger.py [--db data/ledger.db] [--out data] [--seed 0] [--force]
"""

import argparse
import json
from pathlib import Path

from audit_agent.seed import seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/ledger.db"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite existing output")
    args = parser.parse_args()
    summary = seed(args.db, args.out, seed=args.seed, overwrite=args.force)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
