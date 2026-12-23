# CloudAgent · 云地分离与 Agentic RL 基建

**云端编排策略，设备掌握写权限。** 交互和训练共用同一套运行器及 MCP 工具链。以创建区域净收入视图为例，设备提交成功却丢了回执，云端要能恢复任务，不能再写一遍。

| 工程问题 | 实现与实测 | 核查入口 |
| --- | --- | --- |
| **① 云地协同与可靠执行** | 设备主动建立 WebSocket 反向隧道承载标准 MCP。业务修改和回执在同一 SQLite 事务提交。注入提交后断线、事务中进程退出和云端重启，恢复后首个任务只有 **1 个视图，版本只增 1**。 | [本地事务](src/cloudagent/product.py) · [故障测试](tests/test_recovery.py) · [时序图](docs/execution.md) |
| **② 版本化长期记忆** | 将用户事实与依赖四元组契约的步骤分开保存，任务固定快照，执行前在锁内复核，封存事件驱动幂等发布。周起始日变化时首次写对 **0/3 → 3/3**，直接提供当前文档也为 3/3。 | [契约与快照](src/cloudagent/environment_memory.py) · [执行复核](src/cloudagent/mcp_tools.py) · [四类对照](docs/memory.md) |
| **③ 生产同构 Agentic RL 基建** | 训练器经采样桥接管推理，隔离设备、冻结业务态独立评分。单卡 A100 上 **2 步 GRPO、8 条轨迹、87 次调用**。策略版本 0 更新同步后，用版本 1 再采样。 | [采样桥](src/cloudagent/bridge.py) · [训练时序核验](src/cloudagent/learner_audit.py) · [实跑记录](docs/training.md) |

在仓库根目录运行 `uv run --locked python scripts/check_evidence.py`，可核对[记忆实验](evidence/memory.json)与[训练分组和更新时序](evidence/grpo.json)。下方的[故障演示](#故障演示)会实际启动两个本地进程。

## 云端与设备各自负责什么

```mermaid
flowchart LR
    subgraph Cloud[云端]
        R[版本化策略] --> E[任务调度与恢复]
        E <--> DB[(运行记录)]
        M[任务记忆快照] --> R
    end
    subgraph Local[用户设备]
        D[MCP 服务] --> P[本地授权与契约复核]
        P --> S[(业务数据与操作回执)]
    end
    D <-->|设备主动建立 WebSocket 连接| E
    E <-->|模型采样| B[模型服务或训练采样桥]
```

设备持有原始订单库与最终写权限。云端保存会话、计划与执行进度，会接收任务文本、工具参数和返回结果。具体哪些字段离开设备取决于工具接口。

## 故障演示

使用 macOS 或 Linux、Python 3.12 和 uv。默认演示使用确定性模型，启动真实的云端和设备进程，无需 GPU、模型密钥或外部服务。

```bash
uv sync --locked --python 3.12
uv run --locked python scripts/verify_mcp_processes.py
```

脚本自动分配本地端口、丢弃第一次提交回执，再重启两个进程。检查输出中的三个字段。

| 字段 | 预期 | 说明 |
| --- | --- | --- |
| `interactive.lost_commit_response_recovered` | `true` | 重连后取回已提交操作的回执 |
| `interactive.views` 和 `interactive.revision` | 均为 `1` | 第一个任务只产生一个视图，业务版本只递增一次 |
| `restart.selected_session_preserved` | `true` | 重启后能接着原会话执行第二轮，此时版本为 2 |

想自己操作，可在同一目录运行下面的命令，打开[本地工作台](http://127.0.0.1:18766)，点击「开始分析」。按 Ctrl-C 停止两个进程，状态保存在 `.cloudagent/`。

```bash
uv run --locked cloudagent init --cloud-port 18765 --device-port 18766
uv run --locked cloudagent demo --drop-commit-ack-once
```

## 三条代码阅读路径

| 要验证的问题 | 实现 | 对应测试 |
| --- | --- | --- |
| 提交后掉线，如何避免重写？ | [云端调度](src/cloudagent/engine.py) → [反向隧道](src/cloudagent/tunnel.py) → [本地事务](src/cloudagent/product.py) | [崩溃和重投](tests/test_recovery.py) |
| 工具单位变了，哪些记忆仍可用？ | [事实与步骤](src/cloudagent/environment_memory.py) → [执行前复核](src/cloudagent/mcp_tools.py) → [反馈发布](src/cloudagent/run_feedback.py) | [契约漂移](tests/test_environment_memory.py) |
| 如何复用交互运行器训练？ | [采样桥](src/cloudagent/bridge.py) → [隔离设备](src/cloudagent/training_devices.py) → [独立评分](src/cloudagent/evaluation.py) | [采样保真](tests/test_bridge.py) 和 [设备隔离](tests/test_training_devices.py) |

```bash
uv run --locked pytest -q
uv run --locked python scripts/verify_mcp_lifecycle.py
```

本仓库整合了执行与训练主线、长期记忆实验分支。默认演示验证协议和恢复，记忆实验通过专门的测试接入。历史上使用单张 A100 跑过两步 GRPO，训练后端、权重和原始日志未随仓库分发。

## 可选研究脚本

`scripts/` 中的工作流构造与历史审计脚本还需要本地 WorkArena 来源清单、归档或模型服务。远程模型恢复脚本需要独立的权重清单。这些外部输入没有随仓库提供，以上演示与回归测试均不依赖它们。
