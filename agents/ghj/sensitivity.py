"""Frozen post-core sensitivity analysis; never changes the shared study or leaderboard."""

import argparse
import copy
import csv
import importlib.util
import itertools
import json
import random
import statistics
import subprocess
import sys
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime, environment_errors, environment_snapshot
from flbench.repository import CONFIG, COST, MANIFEST, file_hash, load_json, protocol_files, protocol_hash
from flbench.research import load_policy, source_commit

HOME = Path("agents/ghj/sensitivity")
PLAN = HOME / "plan.json"
METHODS = ["configs/baselines/presets/uniform.json",
           "configs/baselines/presets/scaffold-1.json",
           "agents/ghj/configs/candidates/coverage-1-0.2.json"]
CONDITIONS = ["divergent_clients_slow", "divergent_clients_fast", "dirichlet_0.3", "speed_1_2_4"]


def write_json(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def text_hash(path):
    import hashlib
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def definition(root):
    """Freeze exact files and all rows before accessing supplementary test outcomes."""
    config = load_json(root / CONFIG)
    paths = set(protocol_files(root)) | {root / "agents/ghj/policy.py", root / "agents/ghj/sensitivity.py",
                                         root / "tests/test_ghj_sensitivity.py"}
    paths.update(root / p for p in METHODS)
    return {
        "status": "frozen", "owner": "ghj", "campaign_id": "sensitivity-20261130-v2",
        "analysis_type": "post_core_exploratory_sensitivity",
        "parent_protocol_hash": protocol_hash(root), "parent_code_commit": load_json(root / "agents/ghj/COMPLETION.json")["code_commit"],
        "data_manifest_sha256": text_hash(root / MANIFEST),
        "candidate_config_hash": text_hash(root / METHODS[2]),
        "text_hash_normalization": "CRLF to LF, matching Git text canonicalization",
        "supersedes_unexecuted_plan": "agents/ghj/sensitivity/plan-v1-not-executed.json",
        "scope": "Same HAPT test windows already evaluated in the core study; no independent confirmation claim.",
        "budget_sim_seconds": config["evaluation"]["budget_sim_seconds"],
        "final_seeds": config["evaluation"]["final_seeds"],
        "method_paths": METHODS, "conditions": CONDITIONS, "planned_runs": 60,
        "rules": {
            "training_label_divergence": "Jensen-Shannon divergence in natural log units against pooled TRAIN labels only",
            "correlated_mapping": "Sort divergence ascending with seed+30000 shuffled ties; assign time multipliers 1,4,16 in groups of ten; reverse for divergent_clients_fast",
            "label_skew": "Per class Dirichlet(alpha=.3) across 30 clients then multinomial counts; seed+40000; retry only empty-client partitions up to 1000; preserve each training sample exactly once",
            "alternative_time_multipliers": [1, 2, 4],
            "alternative_mapping_seed": "seed+10000, identical client ordering to original mapping",
            "evaluation": "Original per-user test windows, original train-fitted normalization; all 30 identities retained",
            "paired_comparisons": "Frozen coverage candidate minus Uniform and minus preselected SCAFFOLD in every condition; n=5, descriptive and unadjusted exact two-sided sign flips",
            "no_retuning": True, "no_champion_promotion": True,
            "shared_protocol_and_records": "unchanged; supplementary records excluded from scientific leaderboard",
        },
        "source_hashes": {p.relative_to(root).as_posix(): text_hash(p) for p in sorted(paths)},
        "frozen_run_matrix": [{"config": method, "condition": condition, "seed": seed}
                              for condition in CONDITIONS for method in METHODS
                              for seed in config["evaluation"]["final_seeds"]],
    }


def verify_plan(root):
    plan = load_json(root / PLAN)
    actual = definition(root)
    if {k: v for k, v in plan.items() if k != "frozen_at_utc"} != actual:
        raise ValueError("Frozen supplementary definition or its source files changed; use a new version.")
    # The supplementary code, specification, and tests must be in Git before outcomes are read.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    checked = list(plan["source_hashes"]) + [PLAN.as_posix()]
    result = subprocess.run(["git", "diff", "--exit-code", commit, "--", *checked], cwd=root,
                            capture_output=True, text=True)
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit], cwd=root, text=True).splitlines())
    if result.returncode or not set(checked) <= tracked:
        raise ValueError("Commit unchanged supplementary code and plan before execution.")
    source_commit(root, plan["parent_code_commit"])
    return plan, commit


def training_divergences(train):
    import numpy as np
    counts = {c: np.bincount(y.numpy(), minlength=6).astype(float) for c, (_, y) in train.items()}
    pooled = sum(counts.values())
    pooled /= pooled.sum()

    def kl(p, q):
        mask = p > 0
        return float((p[mask] * np.log(p[mask] / q[mask])).sum())

    scores = {}
    for c, count in counts.items():
        local = count / count.sum()
        middle = (local + pooled) / 2
        scores[c] = (kl(local, middle) + kl(pooled, middle)) / 2
    return scores


def speed_mapping(train, condition, seed):
    ids = sorted(train)
    if len(ids) % 3:
        raise ValueError("Sensitivity mappings require three equally sized device tiers.")
    ordered = ids.copy()
    random.Random(seed + (30000 if condition.startswith("divergent_") else 10000)).shuffle(ordered)
    if condition.startswith("divergent_"):
        scores = training_divergences(train)
        ordered.sort(key=lambda c: scores[c], reverse=condition == "divergent_clients_fast")
    tiers = [1, 2, 4] if condition == "speed_1_2_4" else [1, 4, 16]
    return {c: tiers[i * 3 // len(ids)] for i, c in enumerate(ordered)}


def redistribute_dirichlet(train, seed, alpha=.3):
    """Training-only label skew, with an explicit deterministic empty-client policy."""
    import numpy as np
    import torch
    ids = sorted(train)
    x = torch.cat([train[c][0] for c in ids])
    y = torch.cat([train[c][1] for c in ids])
    rng = np.random.default_rng(seed + 40000)
    for attempt in range(1, 1001):
        allocated = [[] for _ in ids]
        for label in range(6):
            positions = np.flatnonzero(y.numpy() == label)
            rng.shuffle(positions)
            counts = rng.multinomial(len(positions), rng.dirichlet(np.full(len(ids), alpha)))
            for bucket, part in zip(allocated, np.split(positions, np.cumsum(counts)[:-1])):
                bucket.extend(part.tolist())
        if all(allocated):
            result = {}
            for c, positions in zip(ids, allocated):
                rng.shuffle(positions)
                index = torch.tensor(positions, dtype=torch.int64)
                result[c] = (x[index].clone(), y[index].clone())
            return result, attempt
    raise ValueError("Could not produce a nonempty Dirichlet partition in 1000 attempts.")


def training_fingerprint(train):
    from benchmark.data import array_hash
    return digest({str(c): array_hash(x.numpy(), y.numpy()) for c, (x, y) in sorted(train.items())})


def sensitivity_dataset(root, plan, row):
    from benchmark.data import load_prepared
    # The parent loader still enforces its frozen protocol and reserved-label gate.
    access = {**plan, "stage": "test", "protocol_hash": plan["parent_protocol_hash"]}
    gate = root / "artifacts" / plan["campaign_id"] / "access.json"
    if gate.exists() and load_json(gate) != access:
        raise ValueError("Supplementary access manifest changed.")
    if not gate.exists():
        write_json(gate, access, exclusive=True)
    data = load_prepared(root, scenario="natural_heterogeneous", evaluation_stage="test",
                         seed=row["seed"], campaign=gate)
    attempts = None
    if row["condition"] == "dirichlet_0.3":
        data.train, attempts = redistribute_dirichlet(data.train, row["seed"])
    mapping = speed_mapping(data.train, row["condition"], row["seed"])
    details = {"condition": row["condition"], "training_fingerprint": training_fingerprint(data.train),
               "speed_multipliers": {str(c): v for c, v in sorted(mapping.items())},
               "training_counts": {str(c): len(y) for c, (_, y) in sorted(data.train.items())},
               "dirichlet_partition_attempts": attempts,
               "training_label_divergences": {str(c): v for c, v in training_divergences(data.train).items()}}
    return data, details


def explicit_metadata(config, dataset, seed):
    from benchmark.interfaces import ClientInfo
    mapping = config["supplement"]["speed_multipliers"]
    if set(mapping) != {str(c) for c in dataset.train}:
        raise ValueError("Explicit speed map does not cover every training identity.")
    return [ClientInfo(c, len(dataset.train[c][1]), mapping[str(c)]) for c in sorted(dataset.train)]


def adapted_simulator(root):
    """Isolated module instance of the unchanged engine, with only metadata injected.

    Shared benchmark.simulator globals remain untouched. All training, messages,
    budget checks, evaluation and SCAFFOLD state use the original engine verbatim.
    The explicit map and training fingerprint enter its hashed config identity.
    """
    spec = importlib.util.spec_from_file_location("ghj_sensitivity_engine", root / "benchmark/simulator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.client_metadata = explicit_metadata
    return module.run_experiment


def execute_campaign(root):
    errors = environment_errors(root)
    if errors:
        raise ValueError("; ".join(errors))
    plan, commit = verify_plan(root)
    environment = environment_snapshot(root)
    configure_cpu_runtime(root, 11)
    engine = adapted_simulator(root)
    for i, row in enumerate(plan["frozen_run_matrix"], 1):
        run_id = f"ghj-{plan['campaign_id']}-{i:03d}"
        target = root / HOME / "runs" / f"{run_id}.json"
        folder = root / "artifacts" / plan["campaign_id"] / run_id
        identity = {"row": row, "supplement_plan_hash": digest(plan)}
        if target.exists():
            previous = load_json(target)
            if previous["identity"] != identity or previous["status"] != "complete":
                raise ValueError(f"Retained failed or incompatible terminal record: {run_id}")
            artifact = root / previous["artifact_uri"]
            if not artifact.is_file() or file_hash(artifact) != previous["artifact_sha256"]:
                raise ValueError(f"Published artifact is missing or modified: {run_id}")
            continue
        record = {"schema_version": 1, "run_id": run_id, "owner": "ghj", "identity": identity,
                  "analysis_type": plan["analysis_type"], "git_commit": commit,
                  "parent_protocol_hash": plan["parent_protocol_hash"], "stage": "test", "j_dev": None,
                  "status": "failed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "environment": environment, "error": None}
        folder.mkdir(parents=True, exist_ok=True)
        try:
            data, details = sensitivity_dataset(root, plan, row)
            config, method, costs = load_json(root / CONFIG), load_json(root / row["config"]), load_json(root / COST)
            config["supplement"] = {**details, **identity}
            write_json(folder / "configuration.json", {"config": config, "method": method, "costs": costs})
            checkpoint = folder / "checkpoint.pt"
            result = engine(root, config, data, load_policy(root, method, row["seed"]), costs,
                            seed=row["seed"], max_rounds=None, budget_seconds=plan["budget_sim_seconds"],
                            scaffold=method.get("scaffold", False),
                            server_learning_rate=method.get("server_learning_rate", 1), capture_curve=True,
                            checkpoint_path=checkpoint, resume_from=checkpoint if checkpoint.exists() else None)
            if result["summary"]["stop_reason"] != "simulated_budget":
                raise ValueError("Supplementary run did not exhaust the complete-round budget.")
            write_json(folder / "summary.json", result["summary"])
            with (folder / "rounds.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for item in result["state"]["logs"]:
                    handle.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
            record.update(status="complete", method_id=method["method_id"], details=details,
                          mean_client_macro_f1=result["summary"]["mean_client_macro_f1"],
                          tail_20_percent_macro_f1=result["summary"]["tail_20_percent_macro_f1"],
                          completed_rounds=result["summary"]["completed_rounds"],
                          sim_seconds_used=result["summary"]["sim_seconds_used"],
                          wall_seconds=result["summary"]["wall_seconds"],
                          up_bytes=result["summary"]["up_bytes"], down_bytes=result["summary"]["down_bytes"])
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        archive_path = folder / "artifacts.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(folder.iterdir()):
                if path.is_file() and path != archive_path:
                    archive.write(path, arcname=path.name)
        record.update(artifact_uri=archive_path.relative_to(root).as_posix(), artifact_sha256=file_hash(archive_path))
        write_json(target, record, exclusive=True)
        print(json.dumps({"run": i, "of": 60, "condition": row["condition"], "method": record.get("method_id"),
                          "seed": row["seed"], "status": record["status"], "f1": record.get("mean_client_macro_f1")}), flush=True)
        if record["status"] != "complete":
            raise ValueError(f"Failed terminal record retained: {run_id}: {record['error']}")


def paired_summary(differences):
    n = len(differences)
    observed = abs(statistics.mean(differences))
    extreme = sum(abs(sum(s * d for s, d in zip(signs, differences)) / n) >= observed - 1e-12
                  for signs in itertools.product((-1, 1), repeat=n))
    return {"n": n, "mean": statistics.mean(differences), "sd": statistics.stdev(differences),
            "differences": differences, "unadjusted_exact_two_sided_sign_flip_p": extreme / 2 ** n}


def report(root):
    plan, _ = verify_plan(root)
    rows, records = [], []
    for i, expected in enumerate(plan["frozen_run_matrix"], 1):
        path = root / HOME / "runs" / f"ghj-{plan['campaign_id']}-{i:03d}.json"
        record = load_json(path)
        if (record["status"] != "complete" or record["identity"] != {"row": expected, "supplement_plan_hash": digest(plan)}
                or file_hash(root / record["artifact_uri"]) != record["artifact_sha256"]):
            raise ValueError(f"Invalid supplementary evidence: {path}")
        records.append(record)
        rows.append({"condition": expected["condition"], "config": expected["config"], "seed": expected["seed"],
                     **{k: record[k] for k in ("run_id", "mean_client_macro_f1", "tail_20_percent_macro_f1",
                        "completed_rounds", "sim_seconds_used", "up_bytes", "down_bytes", "wall_seconds")}})
    groups, comparisons = [], []
    for condition in CONDITIONS:
        lookup = {}
        for method in METHODS:
            selected = [r for r in rows if r["condition"] == condition and r["config"] == method]
            lookup[method] = {r["seed"]: r["mean_client_macro_f1"] for r in selected}
            values = list(lookup[method].values())
            groups.append({"condition": condition, "config": method, "n": len(values),
                           "mean": statistics.mean(values), "sd": statistics.stdev(values),
                           "tail_mean": statistics.mean(r["tail_20_percent_macro_f1"] for r in selected),
                           "rounds_mean": statistics.mean(r["completed_rounds"] for r in selected)})
        for baseline in METHODS[:2]:
            differences = [lookup[METHODS[2]][s] - lookup[baseline][s] for s in plan["final_seeds"]]
            comparisons.append({"condition": condition, "candidate": METHODS[2], "baseline": baseline,
                                **paired_summary(differences)})
    output = root / HOME
    result = {"status": "complete", "analysis_type": plan["analysis_type"], "planned": 60, "complete": len(rows),
              "artifact_checksums_verified": len(rows), "parent_protocol_hash": plan["parent_protocol_hash"],
              "supplement_plan_hash": digest(plan), "groups": groups, "paired_comparisons": comparisons, "rows": rows,
              "core_study_unchanged": True, "no_test_retuning": True, "champion_promoted": False,
              "not_additional_independent_confirmation": True}
    write_json(output / "results.json", result)
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ghj 稳健性补充实验", "", "## 范围与证据等级", "",
             "2026-11-30：原175次核心正式矩阵完成后，对已冻结候选及Uniform、预选SCAFFOLD开展60次补充分析。",
             "候选、学习率、绝对预算B、参考成本、训练步数与原测试窗口不变。新增条件在本批运行前固定并提交Git；",
             "核心测试结果此前已经可见，因此本批属于探索性稳健性分析，不构成新的独立确认，也不将原175次改称235次预注册核心实验。",
             "全部60次均保留逐轮日志、配置、模型与SHA-256；独立记录在个人目录，不混入开发排行榜。", "",
             "## 固定条件", "",
             "- divergent_clients_slow / fast：只使用训练标签分布与总体训练分布的Jensen-Shannon散度；散度大的用户分别映射为更慢/更快，两种映射均完整报告。",
             "- dirichlet_0.3：只重分配训练样本；每个类别按Dirichlet(.3)和多项分布分配，遇空用户才按固定RNG顺序重试，不丢弃任何训练样本。用户训练样本量会变化。",
             "- speed_1_2_4：保留原种子的随机用户排序，将设备耗时倍率改为1/2/4，每档10人；绝对B和参考单步成本保持原值。",
             "- 训练分布信息仅供构造受控场景，选择策略只收到原有设备元数据与已付费历史；验证/测试标签不参与场景构造。", "",
             "## 全部结果", "", "| 条件 | 方法 | Macro-F1均值±SD | 尾部20%均值 | 平均轮数 |",
             "| --- | --- | --- | --- | --- |"]
    labels = dict(zip(METHODS, ["Uniform", "SCAFFOLD", "等待覆盖候选"]))
    for group in groups:
        lines.append(f"| {group['condition']} | {labels[group['config']]} | {group['mean']:.6f} ± {group['sd']:.6f} | {group['tail_mean']:.6f} | {group['rounds_mean']:.1f} |")
    lines += ["", "## 逐种子配对比较", "", "差值为候选减对照，种子顺序101、102、103、104、105。", "",
              "| 条件 | 对照 | 配对均值差±SD | 五个差值 | 未校正p |", "| --- | --- | --- | --- | --- |"]
    for comparison in comparisons:
        differences = ", ".join(f"{v:+.6f}" for v in comparison["differences"])
        lines.append(f"| {comparison['condition']} | {labels[comparison['baseline']]} | {comparison['mean']:+.6f} ± {comparison['sd']:.6f} | {differences} | {comparison['unadjusted_exact_two_sided_sign_flip_p']:.4f} |")
    lines += ["", "## 解释边界", "",
              "四条件、两对照产生8个探索性比较；p未做多重比较校正。每条件仅5个相同种子，双侧符号翻转最小p=.0625；不可宣称p<.05或独立验证成功。",
              "相同HAPT测试窗口、相同种子与同一候选使补充条件之间相互关联，不能合并成20个独立重复；模拟设备变化也不等于真实硬件部署。",
              "训练样本重新分配不改变原训练拟合归一化，但使自然用户的训练样本量与内容发生变化；该条件是压力测试。",
              "原核心主条件未证实候选优于预选SCAFFOLD的结论保留；本批不据测试成绩改参、不选择新主条件、不晋级Champion。", "",
              "## 复现与工件", "", "```powershell",
              "uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py run",
              "uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py report", "```", "",
              "同一命令只恢复未终态检查点，并校验/跳过已完成记录；失败终态完整保留并停止，需要新版本活动才能重试。",
              "先按docs/ghj-delivery.md恢复父研究数据与Git历史。补充工件包包含60份原始ZIP与校验清单，解压回仓库相对路径后可执行report核验。", ""]
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"complete": len(rows), "verified_artifacts": len(rows), "report": (HOME / "报告.md").as_posix(),
                      "paired_comparisons": comparisons}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run", "report"])
    args = parser.parse_args()
    if args.command == "freeze":
        value = {**definition(ROOT), "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(ROOT / PLAN, value, exclusive=True)
        print(f"Frozen {value['planned_runs']} rows in {PLAN}; commit before running.")
    elif args.command == "run":
        execute_campaign(ROOT)
    else:
        report(ROOT)


if __name__ == "__main__":
    main()
