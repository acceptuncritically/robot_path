# root 目录说明

是小车大脑端的整理版
它只保留一条最短的主链路, 收下一句中文指令, 调用大模型解析出 6x6 栅格里的目标坐标, 通过 TCP 交给 C 端寻路程序, 再把回包整理成人能看的结果
代码全部放在 factory 子目录里, 日志写在 log 子目录里, 依赖清单在根上的 requirements.txt 里

## 目录结构

```text
root/
├── factory/                 代码
│   ├── main.py              主流程 交互对话 调大模型 调 TCP 打印结果
│   ├── llm_client.py        大模型 自然语言解析成目标坐标
│   ├── tcp_client.py        和 C 端寻路程序通信
│   ├── logger_setup.py      日志 控制台加文件
│   ├── get_path.py          工程根目录和绝对路径的小工具
│   └── config.yml           配置文件 启动时自动读取
├── log/                     运行日志
└── requirements.txt         依赖清单
```

## 运行前准备

需要 Python 3.10 以上, 依赖只有 PyYAML langchain-core langchain-deepseek 三项
在 root 目录里安装依赖

```powershell
cd 'E:\test1\robot_remove\root'
pip install -r requirements.txt
```


```powershell
$py = 'E:\test1\robot_remove\.venv\Scripts\python.exe'
& $py -m pip install -r 'E:\test1\robot_remove\root\requirements.txt'
```

## 配置

配置写在 factory 目录里的 config.yml, 程序启动时自动读取, 不用在命令行后面加参数
host 和 port 是 C 端寻路程序的地址, 默认 127.0.0.1 和 9000
connect_timeout 是连接 C 端的超时秒数, response_timeout 是等待回包的秒数
mock 为 true 时不联网, 用关键词和正则直接在本地解析, 适合没有 Key 时演示
once 写一句指令就只跑这一条然后退出, 留空则进入交互模式一句一句输入
selftest 为 true 时只做离线自检, 不调大模型也不连 C 端
log_file 留空时日志写进 root/log/robot_日期.log
如果电脑没有设置 DEEPSEEK_API_KEY, 程序会自动退回 Mock 模式

## 运行步骤

先启动 C 端寻路程序, 新版 planner.exe 已内置 TCP 服务, 直接运行它就会监听 127.0.0.1:9000
旧版 C 代码才需要先启动 C 工程里的 tcp_server.py 桥接脚本; 没有硬件时可以先用仓库里的模拟 C 端

```powershell
$py = 'E:\test1\robot_remove\.venv\Scripts\python.exe'
cd 'E:\test1\robot_remove'
& $py tools\mock_c_server.py --port 9000
```

再开一个终端, 进入 factory 目录运行主程序

```powershell
$py = 'E:\test1\robot_remove\.venv\Scripts\python.exe'
cd 'E:\test1\robot_remove\root\factory'
& $py main.py
```

屏幕出现 指令> 提示以后输入一句中文, 例如 去迷宫右下角, 程序就会依次解析 下发 收包 打印路径
只跑一条指令时, 把 config.yml 里的 once 改成 once: "去迷宫右下角" 再运行 main.py
只做离线自检时, 把 config.yml 里的 selftest 改成 true 再运行 main.py

## 运行顺序示例

这一段按时间顺序说明一次调用里数据怎么在函数之间流动
假设 C 端把一句自然语言交给 root, 内容是 去迷宫右下角, 下面是完整的运行顺序

一句话先看总览, 自然语言先交给 get_decision, 它返回一个决策字典, 决策字典里的坐标交给 send_target, 
它返回一个寻路结果字典, 寻路结果字典里的 path 交给 format_path 得到中文路线, 
整个寻路结果字典交给 json.dumps 得到 JSON 格式的字符串

第一步, C 端把自然语言交给 root
独立运行时这句话来自 main.py 里的 input(), 外部程序调用时可以直接把它交给 llm_client.get_decision

第二步, 自然语言进入 get_decision 函数
get_decision 把这句话和系统提示词 few-shot 示例 历史对话 当前任务状态一起拼成消息交给 DeepSeek,
Mock 模式下改用 mock_decision 的关键词规则, 最后用 parse_json 校验并把模型输出变成决策字典, 返回值大致是

```json
{"action": "intent", "target_x": 5, "target_y": 5, "reply": "好的，去右下角"}
```

action 为 intent 表示要去某个格子, target_x 和 target_y 是 0 到 5 的整数, reply 是给用户看的一句话, 实际文字会随模型输出或 Mock 规则变化

第三步, 把上一步返回值里的 target_x 和 target_y 传给 tcp_client.send_target 函数
send_target 先把坐标拼成紧凑单行 JSON 再补一个换行, 通过 socket 发给 C 端寻路程序, 然后循环收包, 用 check_report 校验 status 和 path, 最后返回寻路结果字典

```json
{"path": [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 2, "y": 0}, {"x": 3, "y": 0}, {"x": 4, "y": 0}, {"x": 5, "y": 0}, {"x": 5, "y": 1}, {"x": 5, "y": 2}, {"x": 5, "y": 3}, {"x": 5, "y": 4}, {"x": 5, "y": 5}], "status": "running"}
```

path 是 A* 算出来的路线, 包含起点 (0,0) 和终点 (5,5), status 为 running 表示规划成功, status 为 fail 时 path 是空数组

第四步, 上一步的返回值有两种用法
要给人看的时候, 把 path 传给 main.format_path 函数, 它返回一句中文

```text
已规划路线：(0,0)->(1,0)->(2,0)->(3,0)->(4,0)->(5,0)->(5,1)->(5,2)->(5,3)->(5,4)->(5,5)，共 10 步
```

要交给程序的时候, 直接把整个寻路结果字典传给标准库的 json.dumps 函数, 它返回一段 JSON 格式的字符串

```text
{"path": [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 2, "y": 0}, {"x": 3, "y": 0}, {"x": 4, "y": 0}, {"x": 5, "y": 0}, {"x": 5, "y": 1}, {"x": 5, "y": 2}, {"x": 5, "y": 3}, {"x": 5, "y": 4}, {"x": 5, "y": 5}], "status": "running"}
```

这段字符串就是整条链路最终返回给 C 端的内容

把上面几步写成代码, 就是下面这个顺序, 每个函数的返回值都接着喂给下一个函数

```python
import json
from llm_client import get_decision
from tcp_client import send_target
from main import format_path
from logger_setup import setup_logger

logger = setup_logger()
decision = get_decision(instruction="去迷宫右下角", history=[], last_target=None, task_state="空闲", use_mock=True, logger=logger)
report = send_target(host="127.0.0.1", port=9000, target_x=decision["target_x"], target_y=decision["target_y"], connect_timeout=3.0, response_timeout=8.0, logger=logger)
text = format_path(report["path"])
final_json = json.dumps(report, ensure_ascii=False)
```

最后得到的 final_json 就是一段 JSON 格式的字符串, 把它返回给 C 端就完成了整条链路
当前 main.py 里的 handle_instruction 做的正是第二到第四步, 只是最后把路径 print 出来给人看
如果 C 端要的是 JSON 字符串, 在 handle_instruction 里把 report 交给 json.dumps 并把结果返回就行

## C 端协议

Python 下发的是 {"target_x": 5, "target_y": 5}, 紧凑单行 JSON, 末尾带一个换行
C 端回包是 {"path": [{"x": 0, "y": 0}], "status": "running"} 或者 {"path": [], "status": "fail"}
回包可以是多行格式化 JSON, 字段顺序不限, 前面带横幅文字也能被正确提取
坐标约定是 6x6 栅格, 左上角 (0,0), x 向下增大, y 向右增大, 取值范围 0 到 5

## 日志

logger_setup.setup_logger 创建名为 robot 的日志器, 同时写控制台和文件
控制台显示 INFO 及以上, 文件记录 DEBUG 及以上, 大模型原始输出 模型解析结果 C 端回包都写在文件里
默认日志文件是 root/log/robot_日期.log, 也可以在 config.yml 的 log_file 里写死路径
get_path.py 里的 get_project_root 和 get_abs_path 根据代码文件位置算出工程根目录, 日志目录就是这样定位的, 和从哪个目录启动程序无关


## 已知限制

真实 C 端的 planner.exe 已内置 TCP 寻路服务, 直接启动即可监听 9000; 旧版 C 代码才需要 tcp_server.py 桥接
真实大模型需要有效的 DEEPSEEK_API_KEY, 接口异常时会重试几次, 失败后给出提示
TCP 断开后不会自动重连, 需要重新启动程序