# 写入后丢失回执

一次创建视图的请求涉及三个不同的状态。云端知道已派发哪个操作，设备知道订单项目是否改变，模型只能看到已返回的工具结果。下面的时序展示它们如何重新对齐。

```mermaid
sequenceDiagram
    participant C as 云端运行器
    participant D as 设备 MCP 服务
    participant S as 设备 SQLite
    D->>C: 建立反向隧道
    C->>C: 持久化待发送动作与操作 ID
    C->>D: change_commit
    D->>S: 同一事务内提交视图和回执
    D--xC: 模拟回执丢失
    D->>C: 重新连接
    C->>D: 重投相同操作 ID 与参数
    D->>S: 重新授权并核对参数摘要
    S-->>D: 读取已有回执
    D-->>C: 返回首次提交结果
```

[运行器](../src/cloudagent/runtime.py)根据当前状态和固定版本生成下一步提议。[调度层](../src/cloudagent/engine.py)负责持久化和实际 I/O。[设备](../src/cloudagent/device.py)主动建连，通过[隧道](../src/cloudagent/tunnel.py)承载 MCP 的 HTTP 请求和响应。设备仍会检查授权范围、实例和业务版本。

| 中断位置 | 正确处理 |
| --- | --- |
| 本地 SQL 已执行，回执尚未写入，进程退出 | 未提交的 SQLite 事务回滚，下次重投重新执行 |
| 事务已提交，回执丢失 | 同一操作 ID、相同参数摘要且授权有效，复用已保存结果 |
| 同一 ID 携带不同参数 | 返回 `IDEMPOTENCY_CONFLICT` |
| 云端重启，仍有未确认操作 | 从持久化状态恢复，用原操作 ID 重投 |
| 采样请求已发出，结果未知 | 保留不确定状态，避免重复采样造成行为偏移 |

这个保证依赖[业务变更与回执共享事务](../src/cloudagent/product.py)。外部支付、邮件等无法参与本地事务的效果需要各自的幂等或对账机制。

## 独立核查

```bash
uv run --locked pytest -q tests/test_recovery.py tests/test_mcp_execution.py tests/test_sessions.py
uv run --locked python scripts/verify_mcp_lifecycle.py
```

生命周期脚本检查同一连接上的目录复用、主动刷新、过期刷新和断线重连。正常连续两轮共调用 12 次工具，仅拉取一次目录。最后一次重连后，工具目录累计拉取 4 次。脚本通过调整时间戳模拟缓存过期。

初始化会生成本地凭据。默认演示只监听回环地址。请将状态目录、设备配置和采样记录留在本地。
