# 当前工作记忆 (`MEMORY.md`)

## 当前环境与协作起点

- 用户为ghj。用户明确要求后续以zzw使用Gemini重构的版本为基础迭代；已继承2026-12-07进入main的`fce08d9`。
- 旧HAPT工作保持在Git历史/原ghj分支，当前使用Fashion-MNIST + SmallCNN云—边—端底座。
- Windows，Ryzen 9 7940HX，约16GB内存；Python3.11.17、PyTorch2.15.0+cpu，训练每进程4线程。安装与锁文件源参数见[复现说明](docs/reproduction.md)。

## 当前状态与未解决问题

- ghj首轮迭代完成：固定尾段云模型平均配合实际FP16下行，开发选择后已冻结并完成三个新种子的测试。
- 验证结果及全部重要负例见[评测](docs/evaluation.md)，实现契约见[设计](docs/design.md)，判断见[研究](docs/research.md)。
- 三个测试种子已知，不能继续在它们上调参后声称独立确认；多alpha仅开发验证，测试alpha=.3/1.0尚未开展。
- WAN下降但LAN/总流量略增；当前只在固定模拟网络与少量种子上有证据，没有真实硬件端到端部署验证。

## 下一步

1. 团队审阅`codex/ghj-gemini-stability`的可消融机制与结果；决定集成。
2. 在新的开发实验中验证尾窗平均与边缘同步周期的相互作用，明确WAN与LAN的折中；结果收束后再制定新的确认方案。

## 必要链接

- [AGENTS.md](AGENTS.md)
- [评测数字](docs/evaluation.md)
- [复现命令](docs/reproduction.md)
- [配置与记账语义](docs/design.md)
