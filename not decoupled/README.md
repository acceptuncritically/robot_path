# 非解耦版本（单文件）

这是与 `E:\deepseek\robot_remove` 解耦版功能对应的非解耦实现，全部逻辑写在一个文件里。

## 文件

```text
not decoupled/
├── single_file_brain.py
├── .env.example
└── README.md
```

## 运行

```powershell
cd "E:\test1\robot_remove\not decoupled"
$env:PYTHONUTF8='1'

python single_file_brain.py
python single_file_brain.py --selftest
python single_file_brain.py --once "去迷宫右下角"
```

TCP 联调彩排：

```powershell
python E:\deepseek\robot_remove\tools\mock_c_server.py --port 9000
python single_file_brain.py --transport tcp --tcp-port 9000
```

串口联调：

```powershell
pip install pyserial
python single_file_brain.py --transport serial --serial-port COM3 --baudrate 115200
```

## 已实现功能

- 控制台连续对话，输入 q 或 退出 结束。
- 离线 Mock 大模型，按规则理解中文指令。
- 真实大模型调用，OpenAI 兼容接口，通过环境变量配置。
- 坐标解析、类型校验、0 到 5 范围校验、越界自动重试。
- 模型输出带围栏、带解释文字、多个目标、无法确定目标等异常处理。
- Mock 传输层，按 C 端实际 6×6 障碍地图和 BFS 语义返回结果。
- TCP 传输层，按 JSON 对象完整接收，兼容多行格式化 JSON 和横幅噪声。
- 串口传输层，按 JSON 对象完整接收。
- C 端 running、fail、未知状态、非法回包、超时、通信异常的中文反馈。
- 内置自检 10 个场景。

## 与解耦版的对照

| 项目 | 解耦版 E:\deepseek\robot_remove | 非解耦版本目录 |
|---|---|---|
| 文件数量 | 20 多个模块 | 1 个脚本 |
| 结构 | 分层包，接口抽象，依赖注入 | 函数直连，全局常量，直接 import |
| 换大模型 | 新增 LLMClient 实现 | 修改 call_llm 和 call_real_llm |
| 换通信方式 | 新增 Transport 实现 | 修改 send_target 分支 |
| 配置 | config.py 统一管理 | 直接读环境变量 |
| 日志 | 分层 logging | 只有控制台输出 |
| 单元测试 | 149 个 unittest | 只有内置自检 |
| 协议分帧 | JsonFramer 独立模块 | receive_socket_report 内联实现 |
| 适用场景 | 交付、联调、多人协作、大创申报 | 快速演示、理解流程、对比教学 |

功能行为基本一致，差别主要在可替换性、可测试性和代码组织方式。

## 配置

复制 `.env.example` 为 `.env` 后填写，或直接设置环境变量。

```text
BRAIN_LLM_PROVIDER=mock 或 openai
BRAIN_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
BRAIN_LLM_API_KEY=sk-你的Key
BRAIN_LLM_MODEL=qwen-plus
BRAIN_TRANSPORT=mock 或 tcp 或 serial
BRAIN_TCP_HOST=127.0.0.1
BRAIN_TCP_PORT=9000
BRAIN_SERIAL_PORT=COM3
BRAIN_BAUDRATE=115200
BRAIN_REPORT_TIMEOUT=5
```

## 与 C 端协议

下发：

```json
{"target_x":5,"target_y":5}
```

回包成功：

```json
{"path":[{"x":0,"y":0},{"x":1,"y":0}],"status":"running"}
```

回包失败：

```json
{"path":[],"status":"fail"}
```

坐标约定：6×6 栅格，左上角 (0,0)，x 向下为行，y 向右为列，范围 0 到 5。

## 已知简化

- 没有独立单元测试文件，只有内置自检。
- 没有分层日志，只有控制台打印。
- 任务之间每次重新建立 TCP 连接或打开串口，不做长连接复用。
- 真实大模型网络错误只做一次简单重试。
- C 端当前仍把目标坐标写死，也没有读取标准输入或串口，因此真实联调前需要按解耦版文档中的说明改造 C 端。