"""Render a concise Chinese report from verified, complete three-round evidence."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.repository import load_json


def main():
    data = load_json(ROOT / "agents/zzr/evidence/combined.json")
    mechanisms = load_json(ROOT / "agents/zzr/evidence/mechanism-checks.json")
    if data["status_counts"] != {"complete": 60} or not mechanisms["passed"]:
        raise ValueError("Report requires all 60 completed runs and mechanism checks")
    comps, groups = data["comparisons"], data["groups"]
    primary = "zzr_scaffold_batched-minus-scaffold_uniform"
    fresh = comps["fresh_development:" + primary]
    pooled = comps["all_development:" + primary]
    keep = fresh["mean_delta"] >= .005 and fresh["wins"] >= 4 and pooled["mean_delta"] >= 0
    verdict = "保留为下一阶段性能候选，仍需新独立评估" if keep else "不保留为优于强基线的性能候选；保留代码与效率诊断，停止本轮参数探索"
    lines = ["# zzr 三轮研究结论（2026-11-29）", "", f"**判断：{verdict}。**",
        f"新增6个开发种子，组批SCAFFOLD相对原最强基线的配对均值差为{fresh['mean_delta']:+.9f}"
        f"（{fresh['mean_delta']*100:+.4f}个百分点），{fresh['wins']}/6胜；"
        f"合并9个开发种子差为{pooled['mean_delta']:+.9f}。实际意义阈值为0.005。",
        "", "本轮登记并实跑60次研究运行：第1轮18、第2轮12、第3轮30；54次完整B、6次等100轮partial。"
        "全部训练/开放验证，确认/测试运行0次，无失败终态。原372条团队记录全部保留。"
        "首轮18次是基线复现，不是额外独立种子；新6种子也只是同一开放数据的开发重复。另有共享41项与工作区6项工程测试（包含短程训练/恢复）及选择器开销测量，均不计为独立科研重复。",
        "", "## 主指标：必须与原最强基线比较", "",
        "| 开发种子组 | 组批SCAFFOLD | 原SCAFFOLD | 配对差±SD | 胜出 |",
        "| --- | --- | --- | --- | --- |"]
    for key, label in (("original3", "11/22/33（方向选择）"), ("fresh_development", "44/55/66/77/88/99（新增）"), ("all_development", "全部9个（描述性合并）")):
        value = comps[key + ":" + primary]
        lines.append(f"| {label} | {value['candidate_mean']:.6f} | {value['control_mean']:.6f} | {value['mean_delta']:+.6f} ± {value['sd_delta']:.6f} | {value['wins']}/{value['n']} |")
    lines += ["", "| 种子 | 候选−原最强基线 |", "| --- | --- |"]
    for seed, delta in pooled["deltas"].items():
        lines.append(f"| {seed} | {delta:+.9f} |")
    lines += ["", "以上为开放验证探索性证据，不宣称独立确认或总体泛化。配对符号翻转p值完整保留在combined.json，"
        "多重比较及方向选择未经独立校正，不把它当作获胜证据。种子同时改变初始化、minibatch和速度映射，不能将每位用户/窗口冒充独立种子。",
        "", "## 第1轮：审阅→诊断→提出可证伪假设", "",
        "继承ghj冻结hapt-v3-ghj-costs，B=9.836224400345905、LR=.1、6人/轮、4step/人。"
        "逐项检查预热、控制变量通信、额外计算、预算预检、数据访问与随机源。新增development-only工作区runner、提交检查与证据分析。",
        "", "18次六基线配对复跑，分数、轮数、预算及字节与既有开发记录逐项完全相同。"
        "Fast(0)306轮却仅让20名非快用户参与预热，F1=.885686；Uniform=.889707。"
        "随机轮转约200轮且参与近乎均衡，却仍承担混速同步等待；最强基线SCAFFOLD=.901604。",
        "", "H1：纯速度偏好可能牺牲代表性；观察支持其限制，但未单独证明覆盖对F1的因果作用。"
        "H2：等参与速度组批可减少max计费等待，但更新相关性可能抵消质量收益。据此进入第2轮，不搜索等待阈值。",
        "", "## 第2轮：实现→同预算比较→选择复验方向", "",
        "新增每周期30人各一次的速度组批：随机化身份和速度档顺序，再稳定排序，每轮6人。"
        "不组批控制消费相同随机数、同周期全覆盖、同计费，只取消排序；不读取标签或损失。"
        "FedAvg/SCAFFOLD×组批/不组批2×2，共12次。",
        "", "| 第2轮配置 | F1均值±SD | 平均轮数 | 参与CV |", "| --- | --- | --- | --- |"]
    for group in groups:
        if group["campaign"] == "r2-batching-v1":
            lines.append(f"| {group['method']} | {group['f1_mean']:.6f} ± {group['f1_sd']:.6f} | {group['rounds_mean']:.3f} | {group['participation_cv_mean']:.4f} |")
    lines += ["", "FedAvg组批相对同代码控制下降.002011；SCAFFOLD组批相对同代码控制+.006162，"
        "但相对原最强基线仅+.001042、1/3胜。拒绝用较弱消融对照代替最强对照。"
        "第3轮只冻结SCAFFOLD版本增加开发种子，不调整任何参数。",
        "", "## 第3轮：新增开发种子→机制消融→收敛判断", "",
        "18次新增种子完整B比较（候选/不组批/原强基线）；6次等100轮partial；6次自然同构完整B。"
        "运行前规则是新增均值至少+.005、至少4/6正、9种子均值非负且机制支持，才值得作为性能候选继续。",
        "", "| 第3轮主场景方法 | F1均值±SD | 平均轮数 | 同步等待总和 | 最差20%用户F1 |",
        "| --- | --- | --- | --- | --- |"]
    for group in groups:
        if group["campaign"] == "r3-replication-v1" and group["scenario"] == "natural_heterogeneous" and group["fidelity"] == "full":
            lines.append(f"| {group['method']} | {group['f1_mean']:.6f} ± {group['f1_sd']:.6f} | {group['rounds_mean']:.3f} | {group['synchronization_wait_seconds_mean']:.6f} | {group['tail_f1_mean']:.6f} |")
    matched = comps["matched100:scaffold_batched-minus-unbatched"]
    homo = comps["homogeneous:scaffold_batched-minus-unbatched"]
    within = comps["fresh_development:zzr_scaffold_batched-minus-zzr_scaffold_unbatched"]
    lines += ["", f"- 新6种子与同代码不组批控制的差：{within['mean_delta']:+.9f}，{within['wins']}/6胜。",
        f"- 等100轮差：{matched['mean_delta']:+.9f}，{matched['wins']}/3胜。检查点核验每人均20次参与，客户端minibatch RNG完全相同；区别为组批/更新时序及相应模型路径。此诊断不是完整B主指标。",
        f"- 自然同构差：{homo['mean_delta']:+.9f}。3对完整训练的选择轨迹、模型张量、预算和成绩逐项完全一致，支持速度分档是介入点，排除了隐性同构训练改动。",
        "- 组批保持周期等参与并减少混速等待；更多完整轮数本身是合法时间效率收益。它不保证更好的每次更新或更高最终F1。消融仅支持当前实现/场景，不外推所有联邦任务。",
        "", "## 计费、实现与数据边界", "",
        "共享训练、数据、成本、预算和协议哈希均未改变。两种新选择器同用现有oort成本档38.6µs作为明确的保守上界，"
        "不声称使用Oort；实测select+observe中位8.35–8.50µs，p99≤34.0µs，原始4124个时间测量保留。"
        "每次运行验证已提交的计费证据与策略哈希。未增加每次参与的训练步数、开放额外标签、免费计算或改预算；总更新数可因节约时间而增加。"
        "这仍是固定参考系数的模拟，非真实部署时延保证。实际wall/cpu逐次保留；主结论不以本机wall排序。",
        "", "缓存访问审计打开30人训练及20人开放验证，共2748/799窗口，未打开确认/测试缓存。"
        "原始HAPT总验证1194窗口包含全部30人，不能误写为本轮可见数量。共享41项回归和工作区6项检查通过；"
        "精确检查点机制证据与最终完整性核验另见evidence目录。",
        "", "## 交付、继承与下一步", "",
        "- 继承：ghj的训练/数据/成本/强基线、372条历史终态、草稿PR #1及先前175正式矩阵；未改写历史或把它们计作本轮新增。",
        "- 本轮新增：policy.py、development-only runner、三个提交前冻结的活动、60条终态及本地全工件、配对/机制分析、RESEARCH/HANDOFF及MIDTERM_OUTLINE。",
        "- 未验证：独立新数据/未见用户泛化、真实设备时延、新的正式评估；本轮未重开确认/测试，也没有Champion晋级。",
        f"- 当前决策：{verdict}。不根据旧确认/测试重新调参。",
        "- 下一研究方向（尚未验证）：先用已付费参与历史诊断旧loss对后续训练反馈的预测性；若有证据，再预注册单一反馈策略与同速度/同覆盖随机控制，不能让选择器窥探未选用户当前loss。不要继续微调本轮组批参数追逐旧开放分数。",
        "- 后续若要提出新的泛化主张，应先登记独立数据或新受试者方案，再冻结候选、预算/成本、主对照和一次性矩阵；不是只给旧测试换随机种子。",
        "", "复现命令和原始代码提交见[REPRODUCE.md](REPRODUCE.md)，中期8页提纲见[MIDTERM_OUTLINE.md](MIDTERM_OUTLINE.md)。"
        "每轮原始结果、完整逐种子差、所有工件URI/SHA及负结果见[evidence/combined.json](evidence/combined.json)。"
        "提交和工件只在本地，未push/合并/发布。用户中期要求文档未加入研究提交，SHA256与原备份一致。", ""]
    (ROOT / "agents/zzr/RESULTS.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(verdict)


if __name__ == "__main__":
    main()
