"""Verify archived memory failures and reproduce the startup memory figure."""
from argparse import ArgumentParser
from pathlib import Path

from physgraph.experiments.flow_m4_memory_replay import replay


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("historical-root","evidence","measurement","split-ledger","cold-ledger","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    replay(args.historical_root,args.evidence,args.measurement,args.split_ledger,args.cold_ledger,args.output)
