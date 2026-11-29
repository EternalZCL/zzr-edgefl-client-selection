"""Read-only audit of immutable records, code-before-run provenance and artifacts."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.repository import load_json, file_hash, protocol_hash
from flbench.research import write_json


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def main():
    checked = []
    for round_num in (1, 2, 3):
        path = f"agents/zzr/configs/round{round_num}.json"
        spec = load_json(ROOT / path)
        commit = git("log", "-1", "--format=%H", "--", path)
        commit_time = datetime.fromisoformat(git("show", "-s", "--format=%cI", commit))
        for index, row in enumerate(spec["runs"], 1):
            run_id = f"zzr-{spec['campaign_id']}-{index:03d}"
            record = load_json(ROOT / "agents/zzr/runs" / (run_id + ".json"))
            summary = load_json(ROOT / "artifacts" / run_id / "summary.json")
            config = load_json(ROOT / "artifacts" / run_id / "configuration.json")
            logs = [json.loads(line) for line in (ROOT / "artifacts" / run_id / "rounds.jsonl").read_text().splitlines()]
            assert record["status"] == "complete" and record["owner"] == "zzr"
            assert record["git_commit"] == commit == config["code_commit"]
            assert datetime.fromisoformat(record["created_at"]) >= commit_time
            assert record["stage"] == "development" and record["evaluation_scope"] == "search_validation"
            assert record["seed"] == row["seed"] and record["scenario"] == row["scenario"]
            assert record["protocol_hash"] == spec["protocol_hash"] == protocol_hash(ROOT)
            assert record["config_hash"] == file_hash(ROOT / row["config"])
            assert record["artifact_sha256"] == file_hash(ROOT / record["artifact_uri"])
            assert record["cost_hash"] == file_hash(ROOT / "configs/system/cost_model.json")
            assert record["budget_sim_seconds"] == 9.836224400345905
            assert len(logs) == record["completed_rounds"] == summary["completed_rounds"]
            assert summary["training_steps"] == len(logs) * 24
            assert all(len(v["selected_clients"]) == len(set(v["selected_clients"])) == 6 for v in logs)
            assert all(v["sim_seconds_used"] <= record["budget_sim_seconds"] for v in logs)
            assert all(a["sim_seconds_used"] < b["sim_seconds_used"] for a,b in zip(logs,logs[1:]))
            if record["fidelity"] == "full":
                assert summary["stop_reason"] == "simulated_budget"
            else:
                assert record["completed_rounds"] == row["max_rounds"] == 100
            checked.append({"run_id":run_id,"source_commit":commit,"code_committed_before_run":True,"hashes_budget_and_steps_valid":True})
    assert len(checked) == 60
    unchanged = ["benchmark", "flbench", "baselines", "configs", "PROTOCOL.md", "pyproject.toml", "uv.lock", "agents/ghj",
                 "shared/CHAMPION_DEV.json", "shared/CHAMPION_FINAL.json"]
    assert not git("diff", "d24760b", "--name-only", "--", *unchanged)
    document_hash = file_hash(ROOT / "docs/course-requirements.md")
    assert document_hash == "3039a07b36cb122086b34390641649c4e5d5fa72f6b01387e314af367dad402c"
    assert document_hash == file_hash(ROOT / "artifacts/zzr-three-rounds/course-requirements.preserved.md")
    assert not git("diff", "--cached", "--name-only", "--", "docs/course-requirements.md")
    write_json(ROOT / "agents/zzr/evidence/delivery-audit.json", {"passed": True,
        "checks": checked, "shared_protocol_and_ghj_and_champions_unchanged": True,
        "user_document_preserved_sha256": document_hash,
        "engineering_checks": {"shared_test_cases":41,"workspace_test_cases":6,
            "shared_suite_runs":2,"workspace_suite_runs":1,
            "transient_check": "check_repo during the active campaign reported stale generated views; final sync/check must pass after completion."},
        "peak_memory_bytes": None, "independent_confirmation_runs": 0, "test_runs":0,
        "artifacts_local_only": True})
    print("60 immutable runs: commits preceded execution; hashes, stages, budget, steps, inherited sources and preserved user file verified.")


if __name__ == "__main__":
    main()
