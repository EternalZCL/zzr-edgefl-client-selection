"""zzr development-only adapter of flbench.research at d24760b.
Training, accounting, evaluation and append-only publishing remain shared.
Only ownership, workspace sources/config validation and policy loading differ.
"""

import sys
import argparse
import copy
import importlib.util
import json
import subprocess
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flbench.environment import configure_cpu_runtime, environment_errors, environment_snapshot
from flbench.records import SCOPES, publish_record, published_records
from flbench.repository import CONFIG, COST, MANIFEST, file_hash, find_root, load_json, protocol_hash, readiness_errors


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def load_policy(root, method, seed):
    from baselines.uniform import UniformPolicy
    from baselines.scheduling import RoundRobinPolicy, FastRandomPolicy, OortPolicy

    kind = method.get("selector", "uniform")
    settings = method.get("selector_config", {})
    classes = {"uniform": UniformPolicy, "round_robin": RoundRobinPolicy,
               "fast_random": FastRandomPolicy, "oort": OortPolicy}
    if kind == "zzr_history_choice":
        from agents.zzr.feedback_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_loss_stratified":
        from agents.zzr.stratified_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_class_gradient":
        from agents.zzr.class_gradient_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_refresh_fast":
        from agents.zzr.refresh_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_loss_rank":
        from agents.zzr.loss_rank_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_full_loss":
        from agents.zzr.full_loss_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_geometry":
        from agents.zzr.geometry_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_update_strata":
        from agents.zzr.update_strata_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_direction_strata":
        from agents.zzr.direction_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_loss_snr":
        from agents.zzr.loss_snr_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_cohort_repeat":
        from agents.zzr.cohort_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_head_forecast":
        from agents.zzr.head_forecast_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_forecast_partition":
        from agents.zzr.forecast_partition_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_compact_forecast":
        from agents.zzr.compact_forecast_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_phased_forecast":
        from agents.zzr.phased_forecast_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_block_forecast":
        from agents.zzr.block_forecast_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_control_residual":
        from agents.zzr.control_residual_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_flipflop":
        from agents.zzr.flipflop_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_antithetic":
        from agents.zzr.antithetic_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_size_choice":
        from agents.zzr.size_choice_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_tier_balance":
        from agents.zzr.tier_balance_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_pure_tier":
        from agents.zzr.pure_tier_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_gradient_moments":
        from agents.zzr.gradient_moments_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_loss_memory":
        from agents.zzr.memory_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_alignment":
        from agents.zzr.alignment_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_batched_cohort":
        from agents.zzr.batched_cohort_policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "zzr_balanced_batch":
        from agents.zzr.policy import Policy
        return Policy(seed=seed, **settings)
    if kind == "ghj_coverage":
        spec = importlib.util.spec_from_file_location("edgefl_agent_ghj", root / "agents/ghj/policy.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Policy(seed=seed, **settings)
    return classes[kind](seed=seed, **settings)


def research_paths(root):
    from flbench.repository import protocol_files
    return [p.relative_to(root).as_posix() for p in protocol_files(root)] + [
        "agents/ghj/policy.py", "scripts/research.py"] + [
        p.relative_to(root).as_posix() for p in (root / "agents/zzr").glob("*.py")]


def source_commit(root, expected=None):
    commit = expected or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    result = subprocess.run(["git", "diff", "--exit-code", commit, "--", *research_paths(root)],
                            cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Commit research sources and protocol before scientific runs.")
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit], cwd=root, text=True).splitlines())
    if not set(research_paths(root)) <= tracked:
        raise ValueError("Uncommitted research sources cannot be used for scientific evidence.")
    return commit


def _archive(folder):
    destination = folder / "artifacts.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path != destination and path.name != "record.json":
                archive.write(path, arcname=path.name)
    return destination


def execute(root, method_path, *, scenario, seed, run_id, stage="development", campaign=None,
            max_rounds=None, fidelity="full", expected_commit=None, dataset=None, environment=None):
    from benchmark.data import load_prepared
    from benchmark.references import run_reference
    from benchmark.simulator import run_experiment

    if stage != "development" or campaign is not None:
        raise ValueError("zzr iteration runner only permits open development evaluation.")
    method_path = (root / method_path).resolve()
    if not method_path.is_relative_to(root):
        raise ValueError("Method config must be inside the repository.")
    method = load_json(method_path)
    commit = source_commit(root, expected_commit)
    relative_method = method_path.relative_to(root).as_posix()
    committed = subprocess.check_output(["git", "show", f"{commit}:{relative_method}"], cwd=root)
    if committed.replace(b"\r\n", b"\n") != method_path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Method configuration differs from its immutable commit.")
    billing_evidence = None
    personal_sources = {"zzr_balanced_batch": "agents/zzr/policy.py",
                        "zzr_history_choice": "agents/zzr/feedback_policy.py",
                        "zzr_loss_stratified": "agents/zzr/stratified_policy.py",
                        "zzr_class_gradient": "agents/zzr/class_gradient_policy.py",
                        "zzr_refresh_fast": "agents/zzr/refresh_policy.py",
                        "zzr_loss_rank": "agents/zzr/loss_rank_policy.py",
                        "zzr_full_loss": "agents/zzr/full_loss_policy.py",
                        "zzr_geometry": "agents/zzr/geometry_policy.py",
                        "zzr_update_strata": "agents/zzr/update_strata_policy.py",
                        "zzr_direction_strata": "agents/zzr/direction_policy.py",
                        "zzr_loss_snr": "agents/zzr/loss_snr_policy.py",
                        "zzr_cohort_repeat": "agents/zzr/cohort_policy.py",
                        "zzr_batched_cohort": "agents/zzr/batched_cohort_policy.py",
                        "zzr_alignment": "agents/zzr/alignment_policy.py",
                        "zzr_loss_memory": "agents/zzr/memory_policy.py",
                        "zzr_gradient_moments": "agents/zzr/gradient_moments_policy.py",
                        "zzr_pure_tier": "agents/zzr/pure_tier_policy.py",
                        "zzr_tier_balance": "agents/zzr/tier_balance_policy.py",
                        "zzr_size_choice": "agents/zzr/size_choice_policy.py",
                        "zzr_antithetic": "agents/zzr/antithetic_policy.py",
                        "zzr_head_forecast": "agents/zzr/head_forecast_policy.py",
                        "zzr_forecast_partition": "agents/zzr/forecast_partition_policy.py",
                        "zzr_compact_forecast": "agents/zzr/compact_forecast_policy.py",
                        "zzr_phased_forecast": "agents/zzr/phased_forecast_policy.py",
                        "zzr_block_forecast": "agents/zzr/block_forecast_policy.py",
                        "zzr_control_residual": "agents/zzr/control_residual_policy.py",
                        "zzr_flipflop": "agents/zzr/flipflop_policy.py"}
    if method["selector"] in personal_sources:
        evidence_path = root / method["billing_evidence"]
        billing_evidence = load_json(evidence_path)
        prior = subprocess.check_output(["git", "show", f"{commit}:{method['billing_evidence']}"], cwd=root)
        if prior.replace(b"\r\n", b"\n") != evidence_path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Commit selector timing evidence before experiments")
        if (not billing_evidence["pass"] or billing_evidence["policy_sha256"] != file_hash(root / personal_sources[method["selector"]])
                or billing_evidence["cost_hash"] != file_hash(root / COST)
                or billing_evidence["charged_seconds"] != load_json(root / COST)["selector_seconds"]["oort"] * method.get("selector_config", {}).get("cost_units", 1)):
            raise ValueError("Selector billing envelope is not supported by immutable measurements")
        if method["selector"] == "zzr_gradient_moments":
            expected_local = load_json(root / COST)["selector_seconds"]["oort"] * method["selector_config"]["local_cost_units"]
            if (billing_evidence["trainer_sha256"] != file_hash(root / "benchmark/trainer.py")
                    or billing_evidence["local_step_charged_seconds"] != expected_local):
                raise ValueError("Gradient telemetry requires committed complete local-cost evidence")
        if method["selector"] == "zzr_flipflop":
            if (any(file_hash(root/path)!=sha for path,sha in billing_evidence['dependency_hashes'].items())
                    or file_hash(root/billing_evidence['raw_artifact_uri'])!=billing_evidence['raw_artifact_sha256']):
                raise ValueError('Ordering dependencies and complete raw cost evidence must match')
        if method["selector"] == "zzr_control_residual":
            expected_local = load_json(root/COST)['selector_seconds']['oort']*method['selector_config']['local_cost_units']
            if (billing_evidence['trainer_sha256'] != file_hash(root/'benchmark/trainer.py')
                    or billing_evidence['local_client_charged_seconds'] != expected_local
                    or any(file_hash(root/path)!=sha for path,sha in billing_evidence['dependency_hashes'].items())
                    or file_hash(root/billing_evidence['raw_artifact_uri'])!=billing_evidence['raw_artifact_sha256']):
                raise ValueError('Complete residual local/server/codec measurements must match frozen sources')
        if method["selector"] in {"zzr_head_forecast", "zzr_forecast_partition", "zzr_phased_forecast", "zzr_block_forecast", "zzr_compact_forecast"}:
            expected_local = load_json(root / COST)["selector_seconds"]["oort"] * method["selector_config"]["local_cost_units"]
            if (billing_evidence["trainer_sha256"] != file_hash(root / "benchmark/trainer.py")
                    or billing_evidence["local_client_charged_seconds"] != expected_local):
                raise ValueError("Head forecasts require committed complete local-cost evidence")
        if method["selector"] in {"zzr_forecast_partition", "zzr_phased_forecast", "zzr_block_forecast", "zzr_compact_forecast"}:
            if any(file_hash(root/path)!=sha for path,sha in billing_evidence['dependency_hashes'].items()):
                raise ValueError('Partition dependencies differ from measured source')
            for key in ('reference_time_intercept','reference_time_slope'):
                if method['selector_config'][key]!=billing_evidence[key]:raise ValueError('Changed partition reference objective')
        if method['selector']=='zzr_compact_forecast':
            if file_hash(root/billing_evidence['raw_artifact_uri'])!=billing_evidence['raw_artifact_sha256']:
                raise ValueError('Compact forecast complete paired cost evidence changed')
        if method["selector"] == "zzr_phased_forecast":
            if billing_evidence['cheap_charged_seconds'] != load_json(root/COST)['selector_seconds']['oort']*method['selector_config']['cheap_cost_units']:
                raise ValueError('Early phase requires its own complete measured server fee')
        if method["selector"] == "zzr_block_forecast":
            if billing_evidence['reuse_charged_seconds'] != load_json(root/COST)['selector_seconds']['oort']*method['selector_config']['reuse_cost_units']:
                raise ValueError('Frozen-group reuse requires complete measured server fee')
    config = copy.deepcopy(load_json(root / CONFIG))
    costs, manifest = load_json(root / COST), load_json(root / MANIFEST)
    if max_rounds is None and readiness_errors(root):
        raise ValueError("Full-budget experiments require a calibrated frozen protocol.")
    if fidelity == "full" and max_rounds is not None:
        raise ValueError("Round-capped runs cannot claim full-budget fidelity.")
    if stage != "development":
        if campaign is None:
            raise ValueError("Reserved-stage experiment requires a campaign.")
        frozen = load_json(campaign)
        allowed = { (row["config"], row["scenario"], row["seed"]) for row in frozen["frozen_run_matrix"] }
        if (relative_method, scenario, seed) not in allowed or frozen["config_hashes"][relative_method] != file_hash(method_path):
            raise ValueError("Run is absent from the frozen reserved-stage matrix.")
    folder = root / "artifacts" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "record.json").exists() or any(r["run_id"] == run_id for r in published_records(root)):
        raise ValueError("Finalized run already exists; use a new run ID.")
    record = {"schema_version": 1, "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
              "owner": "zzr", "method_id": method["method_id"], "parent_method": method.get("parent_method"),
              "hypothesis_id": method.get("hypothesis_id"), "supersedes": None, "git_commit": commit,
              "protocol_hash": protocol_hash(root), "data_hash": manifest["content_sha256"],
              "config_hash": file_hash(method_path), "cost_hash": file_hash(root / COST), "scenario": scenario,
              "seed": seed, "stage": stage, "evaluation_scope": SCOPES[stage], "fidelity": fidelity,
              "budget_sim_seconds": config["evaluation"]["budget_sim_seconds"], "status": "failed",
              "mean_client_macro_f1": None, "j_dev": None, "sim_seconds_used": None, "wall_seconds": None,
              "up_bytes": None, "down_bytes": None, "completed_rounds": None, "artifact_uri": None,
              "artifact_sha256": None, "environment": environment or environment_snapshot(root), "error": None}
    started = time.perf_counter()
    try:
        if dataset is None:
            dataset = load_prepared(root, scenario=scenario, evaluation_stage=stage, seed=seed, campaign=campaign)
        if any(key in method for key in ("learning_rate", "reference", "sample_weighted")):
            raise ValueError("No training overrides or reference runs in this iteration.")
        write_json(folder / "configuration.json", {"protocol": config, "costs": costs, "method": method,
                                                  "seed": seed, "scenario": scenario, "stage": stage,
                                                  "code_commit": commit, "protocol_hash": record["protocol_hash"]})
        if billing_evidence is not None:
            write_json(folder / "selector-cost-evidence.json", billing_evidence)
        if method.get("reference"):
            result = run_reference(root, config, dataset, method["reference"], seed=seed)
            import torch
            torch.save(result["state"], folder / "checkpoint.pt")
        else:
            checkpoint = folder / "checkpoint.pt"
            result = run_experiment(root, config, dataset, load_policy(root, method, seed), costs, seed=seed,
                max_rounds=max_rounds, budget_seconds=config["evaluation"]["budget_sim_seconds"],
                proximal_mu=method.get("proximal_mu", 0.0), scaffold=method.get("scaffold", False),
                server_learning_rate=method.get("server_learning_rate", 1.0),
                sample_weighted=method.get("sample_weighted", False), capture_curve=True,
                checkpoint_path=checkpoint, resume_from=checkpoint if checkpoint.exists() else None)
        summary = result["summary"]
        if not method.get("reference") and fidelity == "full" and summary["stop_reason"] != "simulated_budget":
            raise ValueError("Full-budget experiment ended without exhausting the complete-round budget.")
        write_json(folder / "summary.json", summary)
        with (folder / "rounds.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row in result["state"]["logs"]:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        for key in ("mean_client_macro_f1", "sim_seconds_used", "wall_seconds", "up_bytes", "down_bytes", "completed_rounds"):
            record[key] = summary[key]
        record["status"] = "complete"
        record["j_dev"] = summary["mean_client_macro_f1"] if stage == "development" else None
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["wall_seconds"] = time.perf_counter() - started
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    archive = _archive(folder)
    record["artifact_uri"] = archive.relative_to(root).as_posix()
    record["artifact_sha256"] = file_hash(archive)
    write_json(folder / "record.json", record)
    publish_record(root, record)
    print(json.dumps({"run_id": run_id, "status": record["status"], "method": method["method_id"],
                      "seed": seed, "scenario": scenario, "macro_f1": record["mean_client_macro_f1"],
                      "wall_seconds": record["wall_seconds"], "error": record["error"]}), flush=True)
    return record


def run_campaign(root, path):
    from flbench.leaderboard import synchronize
    from benchmark.data import load_prepared
    spec = load_json(path)
    relative = path.relative_to(root).as_posix()
    # The commit that last changed the manifest freezes both the plan and source.
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", relative], cwd=root, text=True).strip()
    source_commit(root, commit)
    committed = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=root)
    if committed.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Commit the exact campaign before executing it.")
    if spec["stage"] != "development" or spec["protocol_hash"] != protocol_hash(root):
        raise ValueError("Only development under the unchanged team protocol is allowed.")
    existing = {r["run_id"]: r for r in published_records(root)}
    environment = environment_snapshot(root)
    seen = set()
    for index, row in enumerate(spec["runs"], 1):
        identity = (row["config"], row["scenario"], row["seed"], row.get("max_rounds"))
        if identity in seen:
            raise ValueError("Duplicate campaign row.")
        seen.add(identity)
        run_id = f"zzr-{spec['campaign_id']}-{index:03d}"
        if run_id in existing:
            r = existing[run_id]
            if (r["git_commit"] != commit or r["config_hash"] != file_hash(root / row["config"])
                or r["seed"] != row["seed"] or r["scenario"] != row["scenario"]
                or r["stage"] != "development" or r["protocol_hash"] != spec["protocol_hash"]):
                raise ValueError("Existing row identity changed.")
            if r["status"] != "complete":
                raise ValueError("Retained failed row; retry needs a new campaign ID.")
            continue
        data = load_prepared(root, scenario=row["scenario"], seed=row["seed"], evaluation_stage="development")
        record = execute(root, row["config"], scenario=row["scenario"], seed=row["seed"],
            run_id=run_id, max_rounds=row.get("max_rounds"),
            fidelity="partial" if row.get("max_rounds") else "full",
            expected_commit=commit, dataset=data, environment=environment)
        if record["status"] != "complete":
            synchronize(root)
            raise ValueError("Campaign stopped at preserved failure " + run_id)
    synchronize(root)
    print(f"Campaign {spec['campaign_id']}: {len(spec['runs'])} complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    root = find_root()
    errors = environment_errors(root)
    if errors:
        raise ValueError(errors)
    configure_cpu_runtime(root, 11)
    run_campaign(root, (root / args.manifest).resolve())
