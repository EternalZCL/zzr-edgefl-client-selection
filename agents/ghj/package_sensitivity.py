"""Package supplementary evidence, data cache and Git history for offline restoration."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sensitivity

RESTORE = '''"""Validate every payload hash, then restore into a new checkout (no network)."""
import hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
source=Path(__file__).resolve().parent
destination=Path(sys.argv[1]).resolve()
if destination.exists():
    raise ValueError('Choose a new destination; existing files are never overwritten.')
manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
for entry in manifest['files']:
    path=(source/entry['path']).resolve()
    if not path.is_relative_to(source) or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
        raise ValueError('Payload missing or modified: '+entry['path'])
env=dict(os.environ,GIT_CONFIG_COUNT='0')
subprocess.run(['git','clone','--branch','codex/ghj-research-completion',str(source/'project.bundle'),str(destination)],check=True,env=env)
for entry in manifest['files']:
    relative=Path(entry['path'])
    if relative.parts[0] not in ('artifacts','data'):
        continue
    target=destination/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/relative,target)
    if relative.name=='artifacts.zip':
        with zipfile.ZipFile(target) as archive:
            for info in archive.infolist():
                if not (target.parent/info.filename).resolve().is_relative_to(target.parent.resolve()):
                    raise ValueError('Unsafe archive entry.')
            archive.extractall(target.parent)
print('Restored and hash-verified:',destination)
print('Next: uv tool run --from uv==0.12.23 uv sync --locked')
print('Then: uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py report')
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan, commit = sensitivity.verify_plan(ROOT)
    result = sensitivity.load_json(ROOT / sensitivity.HOME / "results.json")
    if result["complete"] != 60 or result["artifact_checksums_verified"] != 60:
        raise ValueError("Complete and verify all supplementary runs first.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    payload = output / "payload"
    payload.mkdir()
    env = dict(os.environ, GIT_CONFIG_COUNT="0")
    subprocess.run(["git", "bundle", "create", str(payload / "project.bundle"),
                    "codex/ghj-research-completion"], cwd=ROOT, env=env, check=True)
    for record_path in sorted((ROOT / sensitivity.HOME / "runs").glob("*.json")):
        record = sensitivity.load_json(record_path)
        archive = ROOT / record["artifact_uri"]
        if sensitivity.file_hash(archive) != record["artifact_sha256"]:
            raise ValueError("Run artifact changed: " + record["run_id"])
        target = payload / record["artifact_uri"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, target)
    cache = ROOT / "data/processed/hapt-v1"
    for path in cache.rglob("*"):
        if path.is_file():
            target = payload / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("results.json", "results.csv", "报告.md", "sensitivity-overview.png", "sensitivity-overview.svg",
                 "sensitivity-overview.pdf", "recovery-validation.json"):
        shutil.copy2(ROOT / sensitivity.HOME / name, output / name)
        shutil.copy2(ROOT / sensitivity.HOME / name, payload / name)
    (payload / "restore.py").write_text(RESTORE, encoding="utf-8")
    (payload / "交付说明.md").write_text(
        "# ghj 稳健性扩展复现包\n\n60次补充运行全部完成。此包包含逐轮工件、模型、处理后数据缓存及完整Git历史。\n"
        "这是核心测试结果已知后新增的探索性分析，不是第二独立数据集或额外独立确认。\n\n"
        "解压到一个目录后执行：\n\n```powershell\npython restore.py 'D:\\Projects\\ghj-sensitivity'\n"
        "cd 'D:\\Projects\\ghj-sensitivity'\nuv tool run --from uv==0.12.23 uv sync --locked\n"
        "uv tool run --from uv==0.12.23 uv run --locked --exact python agents/ghj/sensitivity.py report\n```\n\n"
        "restore.py先核验manifest全部哈希，只恢复到一个不存在的新目录；本机无需访问GitHub。\n"
        "首次安装锁定依赖可能需要网络。报告命令会再次核验60份ZIP。\n"
        "原372份核心研究大工件不重复包含于补充包；如需导出原核心报告，请另恢复2026-10-27完整交付包。\n",
        encoding="utf-8")
    manifest = {"kind": "ghj_post_core_sensitivity_delivery", "commit": commit,
                "campaign_id": plan["campaign_id"], "runs": 60, "files": []}
    for path in sorted(payload.rglob("*")):
        if path.is_file():
            manifest["files"].append({"path": path.relative_to(payload).as_posix(),
                                       "size": path.stat().st_size, "sha256": sensitivity.file_hash(path)})
    sensitivity.write_json(payload / "manifest.json", manifest)
    shutil.copy2(payload / "manifest.json", output / "manifest.json")
    archive_path = output / "ghj-sensitivity-complete.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(payload.rglob("*")):
            if path.is_file():
                compression = zipfile.ZIP_STORED if path.suffix in {".zip", ".bundle", ".npz"} else zipfile.ZIP_DEFLATED
                archive.write(path, path.relative_to(payload).as_posix(), compress_type=compression)
    checksums = []
    for path in sorted(output.iterdir()):
        if path.is_file():
            checksums.append(sensitivity.file_hash(path) + "  " + path.name)
    (output / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(archive_path), "bytes": archive_path.stat().st_size,
                      "sha256": sensitivity.file_hash(archive_path), "payload_files": len(manifest["files"])}, ensure_ascii=True))


if __name__ == "__main__":
    main()
