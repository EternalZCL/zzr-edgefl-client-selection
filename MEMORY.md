# 当前工作记忆 (`MEMORY.md`)

## 当前环境与协作起点

- 用户为ghj；依用户说明继承zzw用Gemini重构并于2026-12-07进入main的`fce08d9`。当前为Fashion-MNIST + SmallCNN云—边—端底座，旧HAPT在历史与原个人分支中。
- Windows、Ryzen 9 7940HX、约16GB内存；Python3.11.17、PyTorch2.15.0+cpu，每训练进程4线程、最多2进程。锁定环境与命令见[复现](docs/reproduction.md)。

## 当前状态与边界

- 个人分支`codex/ghj-gemini-stability`通过PR #5供团队审阅；不自动合并主分支。
- 已完成云FP16+固定B/2尾窗平均，以及端边FP16/云同步间隔2×2消融；后者在`7ccdeea`推送冻结后完成201—205五新种子的配对确认。
- 本轮候选`combined_lan16_tailavg_k2`节省总通信，整体F1接近上一轮；WAN增加、尾部客户端准确率下降，属于可选折中。数字与负例集中见[评测](docs/evaluation.md)，协议见[设计](docs/design.md)，解释见[研究](docs/research.md)。
- 历史101—103与本轮201—205测试结果均已知，且复用同一官方test图像；后续调参只能用开发val，不能重用这些结果声称新确认。多alpha只有开发检查，尚无跨数据集/真实硬件证据。

## 下一步

1. 团队按实际LAN/WAN约束审阅PR #5，选择需要的显式method；代码保留原默认与各项独立消融入口。
2. 如继续研究，先在开发val上核验端边带宽或WAN预算变化下的折中，再为收束候选制定新确认设计。
