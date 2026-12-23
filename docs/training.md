# GRPO 如何复用交互运行器

训练器负责采样分组、计算优势、更新权重及同步策略。CloudAgent 负责把一次采样接入真实工具循环、保留采样证据、核验最终业务状态。两者通过 `cloudagent train-episode` 和 `cloudagent evaluate` 连接。

## 一条 episode 的生命周期

1. [训练适配器](../src/cloudagent/training.py)要求固定的 release ID 和全新工作目录。每次尝试绑定自己的模型端点，向云端提交任务。交互与训练共享 [Engine](../src/cloudagent/engine.py)。
2. 在远程设备模式下，[设备租约](../src/cloudagent/training_devices.py)隔离每条轨迹的数据库、授权和实例身份。训练设备不能指向用户的交互设备。没有设备配置时走沙箱路径。
3. [采样桥](../src/cloudagent/bridge.py)保存上游实际返回的 token IDs、logprobs 和回复。相同请求可复用已完成回执，结果未知时停止。用文本重新分词会改变训练证据。
4. 结束时冻结业务状态，封存采样记录。[评分器](../src/cloudagent/evaluation.py)核对输入、操作回执、采样记录和冻结结果，再计算奖励。部分奖励模式允许正确创建视图但尚未完成导出的轨迹获得部分分数。

## 可在本地验证的部分

在仓库根目录执行。后两条命令需要全新的输出路径。

```bash
uv run --locked pytest -q tests/test_bridge.py tests/test_training_devices.py tests/test_review_regressions.py
uv run --locked python scripts/build_lightning_dataset.py output/tasks
uv run --locked python scripts/remote_grpo/manage.py render-config \
  --template examples/lightning-a100-torch291.yaml \
  --remote-root /opt/example --output output/training.yaml
```

第一条命令验证采样、设备隔离和异常处理。第二条产生 4 个集成任务。第三条将[历史训练配置](../examples/lightning-a100-torch291.yaml)的根目录替换为示例路径。它不会安装训练器或启动 GPU。对接外部训练器时，需准备匹配的模型、训练环境、数据目录和仅限训练设备的凭据，启动云端后把 release 别名解析为不可变 ID。[接口示例](../examples/lightning-overlay.yaml)列出了 Agent 与奖励命令。

## 历史两步实跑

单张 A100 40 GB，Qwen3-1.7B，BF16，LoRA rank 8、alpha 16，学习率 2e-5。每步一个输入，每组采样 4 次，两个训练设备并发。下表来自已有运行记录，本地协议演示不产生这些数值。

| 更新 | 采样策略版本 | 组内奖励 | 模型调用 | 采样 token 数 | 梯度范数 | 变化的参数张量 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 0 | 1、0.5、0.5、0.5 | 41 | 2,903 | 0.374 | 112/224 |
| 2 | 1 | 0、0、0.5、0.5 | 46 | 2,729 | 1.638 | 224/224 |

第一步更新后同步了策略版本 1，第二组使用新版本采样。8 条轨迹共调用模型 87 次，采样 5,632 个 token。两步使用不同初态，不能根据两组均值推断模型能力变化。

两步中采样与训练重算 logprob 的平均绝对误差为 0.002538、0.003675，最大误差为 1.114865、4.487803。原始值保留和重算数值一致是两个独立问题，离群值仍需定位。仓库不包含外部训练后端、模型权重、采样日志或检查点，无法仅凭这些文件复跑历史训练。
