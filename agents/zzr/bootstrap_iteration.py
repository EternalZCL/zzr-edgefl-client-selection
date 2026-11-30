"""One-time construction of the workspace-local runner from the audited team runner.

Retained for provenance; do not run again after starting experiments.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / "flbench/research.py").read_text(encoding="utf-8")
source = source.replace('"""Reproducible scientific runs and append-only campaign execution."""',
    '"""zzr development-only adapter of flbench.research at d24760b.\n'
    'Training, accounting, evaluation and append-only publishing remain shared.\n'
    'Only ownership, workspace sources/config validation and policy loading differ.\n"""')
source = source.replace('import argparse', 'import sys\nimport argparse')
source = source.replace('from flbench.environment import',
    'sys.path.insert(0, str(Path(__file__).resolve().parents[2]))\n\nfrom flbench.environment import', 1)
source = source.replace('    if kind == "ghj_coverage":',
    '    if kind == "zzr_balanced_batch":\n'
    '        from agents.zzr.policy import Policy\n'
    '        return Policy(seed=seed, **settings)\n'
    '    if kind == "ghj_coverage":')
source = source.replace('"agents/ghj/policy.py", "scripts/research.py"]',
    '"agents/ghj/policy.py", "scripts/research.py"] + [\n'
    '        p.relative_to(root).as_posix() for p in (root / "agents/zzr").glob("*.py")]')
source = source.replace('    method_path = (root / method_path).resolve()',
    '    if stage != "development" or campaign is not None:\n'
    '        raise ValueError("zzr iteration runner only permits open development evaluation.")\n'
    '    method_path = (root / method_path).resolve()')
source = source.replace('"owner": "ghj"', '"owner": "zzr"')
source = source.replace('    config["training"]["initial_learning_rate"] = method.get("learning_rate", config["training"]["initial_learning_rate"])',
    '    if any(key in method for key in ("learning_rate", "reference", "sample_weighted")):\n'
    '            raise ValueError("No training overrides or reference runs in this iteration.")')
source = source[:source.index('\ndef run_campaign(')]
source += '''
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
    if committed.replace(b"\\r\\n", b"\\n") != path.read_bytes().replace(b"\\r\\n", b"\\n"):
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
'''
destination = ROOT / "agents/zzr/run_study.py"
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(source, encoding="utf-8", newline="\n")
