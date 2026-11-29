"""Prepare (but do not run or commit) an append-only DEVELOPMENT replay manifest."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.repository import load_json, protocol_hash


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--campaign-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,79}", args.campaign_id):
        raise ValueError("Use a new lowercase campaign id with letters, numbers and hyphens")
    source = (ROOT / args.source).resolve()
    if not source.is_relative_to(ROOT / "agents/zzr/configs"):
        raise ValueError("Only this workspace's development manifests may be replayed")
    spec = load_json(source)
    if spec["stage"] != "development" or spec["protocol_hash"] != protocol_hash(ROOT):
        raise ValueError("Replays cannot change evaluation access or shared protocol")
    spec["replay_of"] = spec["campaign_id"]
    spec["campaign_id"] = args.campaign_id
    spec["note"] = "Same seeds are reproductions, not additional independent repetitions. Commit this plan and current sources before running."
    destination = ROOT / "agents/zzr/configs" / (args.campaign_id + ".json")
    if list((ROOT / "agents/zzr/runs").glob(f"zzr-{args.campaign_id}-*.json")):
        raise ValueError("Campaign already has records; use another id")
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
    relative = destination.relative_to(ROOT).as_posix()
    print(f"Prepared {relative}. Commit it before execution.")
    print(f"uv run --locked --exact python agents/zzr/run_study.py {relative}")
