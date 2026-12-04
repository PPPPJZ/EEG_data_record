# 运动想象 EEG 数据采集

Python 按厂家 `ws_server_example.py` 协议接收 WebSocket EEG 推流，
厂家默认推送 **32 通道、250 Hz**；本分支只保留以下 **11 通道**，
显示、H5 保存、ADFCNN 训练与推理均严格使用此顺序：

`F3、Fz、F4、C3、Cz、C4、P3、Pz、P4、Fp1、Fp2`

**从旧版切换时请新建会话。** 旧版 11 路文件中的 T3、T4 无法替代 Fp1、Fp2。
历史文件可按原标签读取。使用自主学习前，请按下文步骤用新通道数据重新训练 Teacher。

其他通道在接收端选取后即丢弃。浏览器用于实验设置、11 路实时波形检查、
运动想象提示和 teacher 光标反馈。首页提供五种采集模式，另有 `restart_test` 用于续采。

| 模式              | 刺激                                |
| --------------- | --------------------------------- |
| `pure_MI`       | 纯运动想象，沿用原有流程                      |
| `tactile_MI`    | 在运动想象期间给同侧手腕施加高低交替震动              |
| `tactile_MI_v2` | 想象前同侧震动 3 秒，停振 1 秒后显示箭头，每个 trial 共 12 秒 |
| `switch_pure_MI` | 同方向想象三次，中间穿插休息，每个 trial 共 11 秒，仅采集 |
| `self_learning` | 受试者自主选侧，用固定 ADFCNN teacher 控制蓝色小球 |

本目录是可独立运行的发布目录，不依赖 `EEG_data_test` 或其他项目目录。

## 快速启动：已有 EEG\_hardware 环境

在终端中运行：

```bash
conda activate EEG_hardware
cd C:/Users/WAIS/PPPJZ/EEG_data_record
python -m pip install -r requirements.txt
python app.py
```

在其他电脑上，把 `cd` 的路径换成下载后的项目目录；Windows 的 conda 命令
可在 Miniconda Prompt 或已初始化 conda 的 PowerShell 中执行。

浏览器访问 <http://127.0.0.1:8000>。选择模式、确认受试者信息后，
本程序开始监听 **ws\://127.0.0.1:8765**。随后启动支持推流的厂家程序，
连接设备并切换到 **EEG** 模式；本页收到有效数据后才能开始实验。
首次联调建议选择 `pure_MI`，先设置左右手各 1 次并使用新的空输出文件夹。
两种触觉模式还需打开蓝牙及 `HapticL`、`HapticR`。

### 厂家推流接入

本程序已经承担示例的 WebSocket 服务器角色，**不用同时运行
`ws_server_example.py`**，否则会占用同一端口。厂家程序负责硬件连接、启动
采样及发送，本程序不向新设备发送旧 BLE 的开始/停止命令。

#### 已核查的新版厂家程序

2026-11-01 核查的 `exam_app.exe` 已包含
`streamer.streamer.RealtimeWebSocketStreamer`，并在 `ParserThread` 初始化时
读取 `streaming` 配置、启动 WebSocket 客户端。它与旧示例文档中的
`recorder.streamer` 名称不同，不能仅凭旧模块名缺失判断新版不支持发送。
本次核查的 EXE SHA-256：

```text
7c248b517bc9ca34355fecde7557803c51aeb41e92d4140313f5d8df9cced5d3
```

在厂家目录 `config/app_settings.json` 中保留其他配置，只确认以下配置段：

```json
"streaming": {
    "enabled": true,
    "server_url": "ws://127.0.0.1:8765",
    "max_queue_size": 32
}
```

修改配置前关闭厂家程序，修改后重新打开采集界面；上述配置在解析器初始化时读取。
厂家 EXE 与本项目运行在同一台电脑时，两端均使用 `127.0.0.1:8765` 即可。
它与设备的以太网地址是两条不同链路：

| 设置位置                      | 当前设备的设置                                            | 用途            |
| ------------------------- | -------------------------------------------------- | ------------- |
| Windows 以太网               | `192.168.1.10` / `255.255.255.0`，直连时网关和 DNS 留空     | 电脑地址          |
| 厂家“网络连接”窗口                | 设备 IP `192.168.1.144`，掩码 `255.255.255.0`，端口 `5001` | 连接 EEG 硬件     |
| 厂家 `streaming.server_url` | `ws://127.0.0.1:8765`                              | 向本项目推送脑电      |
| 浏览器                       | `http://127.0.0.1:8000`                            | 实验设置和 H5 记录控制 |

这些设备 IP 适用于当前已核查的设备配置，换设备后应以实际设备地址为准。
厂家 EXE 内部使用 TCP `5001` 控制、TCP `5002` 心跳、UDP `5051` 接收数据；
不要把厂家网络连接端口改为 `8765` 或 `5051`。

同机操作顺序：

1. 启动本项目、打开网页，提交受试者信息，进入“设备与信号检查”页，
   确认显示“正在监听 ws\://127.0.0.1:8765”。
2. 从厂家安装目录启动 `exam_app.exe`，选择设备网络地址，点击“连接”。
   “测试连接”只检查控制端口；需要点击“连接”才保存设置并进入采集界面。
3. 在厂家界面点击 **EEG**，确保不是 `NOISE`、`CAL` 或阻抗检测模式，
   并确认厂家界面有持续变化的数据。需要原始数据时按下一节关闭厂家滤波。
4. 保持厂家程序运行，回到本项目网页，等待出现
   “已接收厂家 EEG · 11 通道 · 250 Hz”及持续更新的波形。
5. 点击**本项目网页的“开始采集”**，完成实验后在所选输出目录取得
   `motor_imagery.h5` 和会话 `README.md`。

**不需要点击厂家软件的“开始录制”来启用转发。** 新版
`ParserThread.addDataPoint()` 的 `streamer.stream(...)` 调用位于 EDF
录制判断之外；厂家“开始录制”控制的是它自己的 EDF 保存。
本项目设备检查页只做预览，H5 的正式记录由本项目实验流程控制。

接收 JSON 格式：

```json
{"type": "eeg_data", "data": [[1.0, 2.0], [3.0, 4.0]], "sample_rate": 250}
```

上述只展示 2 通道 × 2 点结构；默认实际需要 32 行，每行是一段连续采样点，
所有行等长。仅接收有限数值，通道数和 250 Hz 必须匹配，不转置、不补零、
不重采样、不乘 `Motren_E` 的 ADC 系数。推流须使用 **uV**。
新版发送端还附带 `timestamp`、`channels`、`samples` 字段；现有接收代码
兼容这些附加字段，无需修改协议。`timestamp` 由发送线程的 `time.time()`
生成，是电脑发送时间，不是硬件采样时间，本项目未用它建立事件索引。
事件索引仍沿用“事件发生时已收到的采样点”规则。

#### 原始数据与厂家滤波

**该新版发送的是** **`current_chunk_filtered_data_for_edf`，与交给 EDF
录制器的是同一批滤波结果。** 数据先由厂家解码、换算为微伏，再经过
`ys_filter`，以及可选的 `internal_filter`，最后进入转发队列。

H5 中 `raw_uv` 表示接收值转为 float32、未经过**本项目**滤波，
不代表厂家转发前没有滤波。已经被厂家滤除的成分无法在本项目中恢复。
需要保留厂家软件滤波前的数据、或用于已有 Teacher 的预处理时：

- 在厂家界面关闭 **BANDPASS** 和 **AC**，不要在正式采集中再次启用。
- 在厂家配置的 `filter` 段中将 `ac_enabled`、`bp_enabled`、
  `ac_50_enabled`、`ac_60_enabled`、`use_internal_filter` 均设为 `false`，
  重新打开采集界面并核对实际开关。仅设置 `display.reference="OFF"`
  或选择 `RAW32` 不等于关闭滤波。
- 本项目仍会独立对网页显示执行 50 Hz 陷波及 5–30 Hz 两级带通，
  H5 保存接收值；无需为了显示波形而启用厂家滤波。

上述方法绕过的是厂家软件滤波，不改变设备本身的模拟或数字前端。
若需要同时保留厂家界面的滤波显示和滤波前的转发数据，应由厂家增加
独立原始数据转发入口，不能通过修改本项目接收端来还原。

厂家发送队列满时会丢弃旧块，消息没有连续采样序号；本项目不能识别所有
上游丢样。厂家缓存与块长度也会影响事件对齐，因此应保持实时短块推流，
不能仅凭网络连接成功判断数据完整。

厂家输入地址、通道布局、断流超时集中在 `config.py` 的
`EEG_WS_*` 和 `EEGStreamConfig`，也可通过参数覆盖：

```bash
python app.py --eeg-ws-host 127.0.0.1 --eeg-ws-port 8765 --eeg-channels 32 --eeg-timeout 3
```

厂家转发目标要与监听地址一致。跨电脑连接时监听可设 `0.0.0.0`，
厂家目标填写本采集电脑的局域网 IP。网页 `--port` 与推流 `--eeg-ws-port`
是两个独立端口。一次只接收一个推流客户端，额外连接被拒绝。
通道顺序以厂家 `data` 的行顺序为准。32 通道默认名称已按本机 YSEEG 厂家
数据库 `eeg.db` 的 `RAW32` 模板 `g1` 字段核对（2026-11-15）：

```text
01–08: F3, Fp1, PG1, T5, T3, F7, T1, A1
09–16: Fp2, PG2, Pz, Cz, Fz, C3, P3, O1
17–24: T2, T6, T4, F8, F4, C4, P4, O2
25–32: X7, X6, X5, X4, X3, X2, X1, A2
```

接收端按名称选取厂家第 **1、13、21、14、12、22、15、11、23、2、9** 行
（从 1 开始），重排为上述 11 路顺序，保持原数值、单位与参考方式。
默认输入表位于 `config.py` 的 `EEG_WS_CHANNEL_LABELS`；更换设备或接线后需重新核对，
可用 `--eeg-channel-labels "名称1,名称2,..."` 按发送顺序覆盖全部输入名称。
`--eeg-channels` 只描述厂家包的行数，不会增加保存或显示的通道数；
缺少所需电极、名称重复或标签数不符时拒绝启动。
若厂家只发 11 行，使用 `--eeg-channels 11` 时默认假定输入已按本页开头的顺序排列。
无标签的数据包无法自动识别接线或旧顺序，请核对发送端，顺序不同时显式传入全部标签。

输出电极定义统一来自 `adfcnn/adfcnn_lib/config.py` 的 `CHANNEL_NAMES`。
H5 的 `channel_count=11`、`channel_labels` 记录最终列顺序，
`acquisition.source_channel_labels` 和 `selected_source_channels` 记录来源映射。
续采要求输出顺序和来源映射一致。旧 8 路、含 T3/T4 的旧 11 路及 32 路文件均不能直接续采。

历史发送模块兼容性测试：在独立 Python 3.10 进程中加载上述 EXE
内嵌的实际发送模块及其 WebSocket 库，输入 32 通道、250 Hz 的测试数据，
由本项目接收、生成预览消息并完成单 trial 的 H5 保存；保存值与收到的
值在 float32 存储精度下逐项一致，畸形包为 0。该验证不依赖厂家 EDF 录制。
该历史测试验证发送模块与本项目的兼容性，不等于验证实际硬件采样、
电极质量、上游滤波状态或硬件到事件的同步精度。

2026-11-22 脑电帽实机联调：网页显示固定 11 路，完成左右提示各 1 个 trial，
H5 为 `(4000, 11)`、250 Hz，采样数覆盖率 100%、异常包 0。该文件直接通过
ADFCNN 读取、GPU 单 epoch 短训练、权重保存加载和自主学习窗口推理。
10 条随机窗口 GPU 测速平均 2.78 ms、最大 3.64 ms（含预处理），
另一次实采窗口反馈为 8.28 ms。仅验证运行链路和速度，不代表分类准确率；
短训权重为临时测试产物，不作为正式 Teacher。

IDE 的 Python 解释器也应选为 `EEG_hardware`。如果 IDE 提示未安装依赖，
先核对解释器是否与终端一致：

```bash
python -c "import sys; print(sys.executable)"
python -m pip check
```

## 新电脑安装

推荐 Python **3.11**，最低 3.10。macOS、Windows、Linux 均使用同一套 Python
代码和 `requirements.txt`，Bleak 自动选择系统原生 BLE 后端。

使用 conda：

```bash
cd EEG_data_record
conda env create -f environment.yml
conda activate EEG_hardware
python app.py
```

已有同名环境时，使用上面的 `pip install -r requirements.txt`，无需重建。
也可以自行创建虚拟环境，然后安装 `requirements.txt`。

`requirements.txt` 显式包含 Pydantic、WebSocket 和 `adfcnn` 所需依赖，不需要
Node.js 或前端构建。Windows/Linux 会安装 PyTorch 2.11.0 + CUDA 12.8 wheel，
其中已包含 CUDA 运行时，无需另装 CUDA Toolkit；ADFCNN 使用 GPU 时仍需兼容
CUDA 12.8 的 NVIDIA 驱动。macOS 安装同版本的 CPU PyTorch。

若希望复用本次 macOS / Python 3.11 下验证的数采直接依赖版本：

```bash
python -m pip install -r requirements.txt -c constraints-tested.txt
```

版本约束不固定平台专用依赖；其他系统仍由 Bleak 自动安装适合的依赖。

### 操作系统准备

| 系统      | 要求                                                                |
| ------- | ----------------------------------------------------------------- |
| macOS   | 开启蓝牙，允许运行 Python 的终端或 IDE 访问蓝牙；权限在“系统设置 → 隐私与安全性 → 蓝牙”中检查         |
| Windows | 推荐 Windows 10/11，使用支持 BLE 的适配器与正常工作的驱动，开启系统蓝牙                     |
| Linux   | 需要运行 BlueZ（建议 5.55 或以上）、D-Bus 和可访问蓝牙适配器的普通用户会话；开启适配器并解除 rfkill 屏蔽 |

Ubuntu / Debian 的 Linux 系统准备示例：

```bash
sudo apt install bluez
sudo systemctl enable --now bluetooth
bluetoothctl power on
```

马达使用广播名定位，不依赖 macOS 地址或特定电脑路径。关闭其他占用
马达的连接程序。厂家 EEG 程序需保持运行。两种触觉模式需要适配器支持同时连接 **2 个 BLE 马达**，
具体能力取决于适配器与驱动。扫描过程串行协调，连接建立后会保持连接。

旧版 BLE 数采和 Teacher 的验证记录不代表新设备已验证。
新版本使用本地 WebSocket 推流测试接收与存储；真实厂家推流、单位和触觉同步仍需实机验证。Python 依赖不能
代替操作系统蓝牙服务、权限或设备驱动。

## self\_learning

选择自主学习后，设置总 trial 数（默认 100）和 teacher 模型绝对路径，
不填写左右手 trial 数，也不连接马达。设备检查页右上显示模型加载及预热状态，
“模型测试”对 10 条随机原始窗口逐条推理并报告耗时。
每个 trial 的 0–3 秒自行决定想象方向，3–13 秒显示蓝色小球；想象窗口收齐
750 点后（通常第 6 秒）开始 40 ms 滑窗反馈。每次 trial 重置缓冲和光标。

本阶段标签为未知 `-1`，模型反馈单独保存，不代表受试者真实选择。
模型只用原始 EEG 窗口的 40 Hz FIR 和标准化，与波形显示滤波独立。
Teacher 固定输入 `(750, 11)`，顺序与显示和 H5 完全一致。旧 8 路模型和含
T3/T4 的旧 11 路模型均不兼容。切换到新版时按以下步骤操作。

1. 用 `pure_MI`、`tactile_MI` 或 `tactile_MI_v2` 新建会话，采集带真实左右手标签的数据，两类都要有有效 trial。
2. 在项目根目录执行 `python adfcnn/teacher.py --data "D:\EEG_data\新会话\motor_imagery.h5"`，替换为实际路径。
3. 在 `self_learning` 页面选择新会话目录生成的 `adfcnn_teacher.pt`，等待模型加载和预热完成。

详见 [ADFCNN 训练与推理](adfcnn/README.md)。单独传给推理接口的数组没有电极标签，调用方需保证列顺序正确。

厂家分块大小决定新窗口的到达频率；建议短块推送以获得及时反馈，40 ms
调度不会创造尚未收到的新采样点。
控制配置在 `self_learning/control.yaml`，详细使用方法见
[自主学习模块说明](self_learning/README.md)。

## 左右手箭头提示实验的操作流程

1. 首页选择 `pure_MI`、`tactile_MI`、`tactile_MI_v2` 或 `switch_pure_MI`。
2. 填写受试者编号、日期、描述、左右手 trial 数、每 N 个 trial 的休息间隔
   和数据目录。左右手默认各 50 个，N 默认 20；每次按指定数量随机排列。
3. 两种触觉模式额外显示震动强度滑条，范围 0–1，步长 0.01，默认 **0.8**。
4. 数据目录需使用当前采集电脑上的绝对路径，允许不存在或为空。非空目录
   会被拒绝，不覆盖已有数据。例如：
   - macOS：`/Users/name/EEG_data/S001_tactile`
   - Windows：`C:\EEG_data\S001_tactile`
   - Linux：`/home/name/EEG_data/S001_tactile`
5. 确认信息后才启动 EEG 接收。设备检查页不限时等待，检查选定的 11 路波形（可滚动）；
   两种触觉模式同时显示左右马达连接状态，并提供“震动测试”。
6. 点击“震动测试”：两侧以设置的高档强度恒定震动 **2 秒**，之后自动停止。
   可重复测试；测试期间不能开始采集。
7. 点击“开始采集”：先显示 5 秒十字准备页，此阶段不保存 EEG。随后进入
   正式 trial。
8. 每完成 N 个 trial 且还有后续 trial，显示 3 秒闭眼提示，再进入 30 秒
   波形监控休息。剩余 6 秒响铃，倒计时归零后进入下一 trial 的休息阶段。
9. 组间休息可暂停，手动点击继续会从头计时完整 30 秒。两种触觉模式此时
   也可测试震动；**测试期间暂缓计时，停止后从剩余时间继续**。原本手动
   暂停的倒计时仍保持暂停。
10. 正式采集或组间休息时按 `Esc` 中断实验，保留已经采集的不完整数据；
    设备检查时按 `Esc` 可以提前停止正在执行的震动测试。

## trial 时序与触觉协议

### tactile_MI_v2 · 想象前震动

每个 trial 共 **12 秒**。全程记录 EEG，三个阶段各有一条进度条。

| 时间 | 画面 | 同侧马达 |
|---|---|---|
| 0–2.5 秒 | 休息及剩余 trial 数 | 停止 |
| 2.5–5.5 秒 | 静息感受震动 | 高低档交替 |
| 5.5–6.5 秒 | 保持同一提示和进度条 | 停止 |
| 6.5–8 秒 | 左或右箭头，开始 5.5 秒想象进度条 | 停止 |
| 8–12 秒 | 黑屏，继续想象 | 停止 |

震动侧与随后的箭头方向一致。事件 120 和 130 标记软件安排的起振与停振边界。
到箭头时若马达尚未完成停止指令，程序中止并回退本 trial。ADFCNN 从箭头出现起取 3 秒。

### switch_pure_MI · 同向间歇想象

每个 trial 共 **11 秒**，无震动。前 3 秒显示休息、剩余 trial 数及独立进度条。
后 8 秒共用一条连续进度条。三次箭头方向相同。

| 想象片段 | 箭头 | 黑屏继续想象 | 随后休息 |
|---|---|---|---|
| 1 | 3–4 秒 | 4–5 秒 | 5–6 秒 |
| 2 | 6–7 秒 | 7–8 秒 | 8–9 秒 |
| 3 | 9–10 秒 | 10–11 秒 | trial 结束 |

两次段间休息在黑屏中央显示“休息”，隐藏剩余 trial 数。全程连续记录 EEG。
三段合计想象 6 秒，随机分配方向、组间休息计数、断点回退均以完整的 11 秒 trial 为单位。
本模式暂不接入 ADFCNN 和自主学习。训练入口会拒绝该模式的文件，避免把休息纳入 3 秒训练窗口。

### pure_MI 与 tactile_MI

这两个模式每个 trial 固定 **8 秒**，第一个 trial 也先休息。

| trial 内时间 | 视觉提示      | pure\_MI | tactile\_MI |
| --------- | --------- | -------- | ----------- |
| 0–2.5 s   | 休息        | 无震动      | 无震动         |
| 2.5–4.0 s | 左/右箭头 cue | 无震动      | 同侧高低交替震动    |
| 4.0–8.0 s | 黑屏运动想象    | 无震动      | 继续同侧高低交替震动  |
| 8.0 s     | trial 结束  | —        | 立即发出停止命令    |

`tactile_MI` 的刺激窗口从 cue 开始到 trial 结束，计划持续 **5.5 秒**，与运动想象进度条一致。

### 两种触觉模式共用的震动设置

左箭头对应 `HapticL`，右箭头对应 `HapticR`。对侧马达保持停止。
准备阶段、trial 休息及组间休息都不施加实验震动；手动测试是单独的 2 秒测试。

高档为滑条设置值，低档为 `max(0, 高档 - 0.15)`。例如高档 0.8 时：

```text
起振后 0.00–0.25 s：0.80
起振后 0.25–0.50 s：0.65
起振后 0.50–0.75 s：0.80
起振后 0.75–1.00 s：0.65
重复至该模式的刺激窗口结束
```

**每 0.25 秒切换一次档位，完整高低周期为 0.5 秒**。低档为非零时属于强度
起伏，不会完全停转。强度以整数百分比 0–100 写入设备；高档 0 时两档均为 0。

使用主机绝对时钟安排切换，避免把每次 BLE 写入耗时累积到后续切换。浏览器
渲染和 BLE 写入均有延迟，因此这是软件同步，不能保证物理起振与屏幕刷新
毫秒级同时发生。系统记录命令请求与返回时间；GATT 返回成功不代表已测量
马达物理起振。

## 断连与停止

两种触觉模式只有在有效 EEG 信号和两个马达均就绪、没有测试运行时，才允许
点击开始。实验正常完成、按 Esc 中断、服务正常关闭时均停止双马达。

正式 trial 期间 EEG/马达断连会终止实验，停止马达，并回退删除当前
未完成 trial 的原始 EEG、事件、震动及反馈记录，只保留完整 trial。
EEG 套接字关闭、连续 3 秒未收到有效 EEG（可配置），或收到不合法的 EEG
数据块均视为信号中断；单纯连上套接字或发送状态消息不算有效信号。
未执行的 trial 仍保留计划行，实际边界重置为 NaN / -1，供之后重做。
准备阶段断连不开始记录（新实验清理临时输出；续采不修改原文件）。
组间休息期间断连会暂停倒计时并自动
重连；所有所需设备就绪、EEG 信号恢复后，操作者点击继续，重新计时 30 秒。

## restart\_test：继续原实验

1. 首页选择 `restart_test`。输入原 H5 的绝对路径，或其所在文件夹；文件夹
   自动定位其中的 `motor_imagery.h5`，文件路径则使用指定文件。
2. 点击“解析文件”，显示原模式、受试者、时长、trial 总数、已完成/剩余数量、
   下一个 trial 和休息位置。路径不正确可直接修改后重新解析。解析是只读操作。
3. 点击“继续实验”，进入原模式的设备检查界面。触觉实验仍须连接两侧马达；
   自主学习恢复原控制参数并校验 Teacher 的 SHA256，需要原路径上的同一模型。
4. 调试完成点击“开始采集”，经过准备阶段后才打开原 H5 续写。取消准备或
   返回修改路径不会改动原数据。旧版中断文件中残留的半个 trial 在此时清理。
5. 续采保持原 trial 序列、编号、分组、时长与刺激设置。例如每 20 次休息，
   第 19 次断连保留 18 次：续做 19、20 后休息，再开始 21。若第 20 次之后
   的休息已经完整结束，则直接做 21；未结束的休息重新执行。

EEG 直接追加至原文件，已完成 trial 数据不重写；允许再次断连并多次续采。
结束后 H5 和数据 README 均为 `complete`，最终 H5 不保留被回退尝试的
abort 事件。中断历史仅追加在数据 README 的“中断记录”，记录 trial 号、
保留数量、时间及原因，并在重写 README 时保留。

`actual_time_s`、`wall_time_s` 在保留段之间连续拼接，后者仍包含有效的
组间休息；被删除尝试、离线等待和重新调试时间不计入。采样索引连续不表示
生理信号在断点处物理连续，分析跨断点的信号时应查阅 README 中的记录。
续采不接受不兼容的采样率、通道、显示滤波设置，或不同的真实/演示运行方式。
旧设备的真实 BLE 文件仍可读取，但不允许将新 WebSocket 设备数据续写到其中；
新设备应新建会话。同配置的 WebSocket 文件可按原流程多次续采。
`Esc` 仍保存已有的部分数据；若之后通过 restart\_test 继续，未完成 trial
同样先清除并重做。

写零失败时程序尝试主动断开该马达，依赖原 XIAO 固件的“断连停机”行为。
进程被强制杀死、主机断电等情况无法由 Python 保证发出停止命令，实机使用
需保留这一固件行为。

## 数据输出与读取

每次实验输出一个 `motor_imagery.h5` 和一个中文 `README.md`。五种模式的
EEG、事件及 trial 索引结构保持兼容，schema 版本为 **1.4**：

| 路径                           | 内容                                               |
| ---------------------------- | ------------------------------------------------ |
| `/metadata/json`             | 受试者信息、模式、震动高档、随机种子、状态和运行环境标记                     |
| `/protocol/json`             | 时序、滤波、类别、触觉协议及事件编码                               |
| `/eeg/raw_uv`                | 250 Hz，选定 11 通道，接收原始微伏数据 `[samples, 11]`，float32 |
| `/events/table`              | 协议事件时间和对应 EEG 样本索引                               |
| `/trials/table`              | 随机序列、block\_id、cue 等实际采样边界                       |
| `/haptics/commands`          | 震动命令侧别、百分比、trial\_id、请求/返回时间、样本索引及成败             |
| `/self_learning/feedback`    | 仅自主学习：窗口边界、模型概率、控制与位置及耗时                         |
| `/self_learning/config_json` | 仅自主学习：teacher 哈希、预处理、控制配置及测速结果                   |
| `/quality`                   | 样本覆盖率、时间误差、异常数据包及震动命令失败数                         |

准备和设备检查 EEG 不保存。组间休息继续接收、滤波和显示 EEG，但不写入
HDF5，也不补零，之后的数据继续追加到同一个文件。设备检查测试不写入
实验文件；组间测试会记录命令，`trial_id=-1`，`context=test`。

无震动模式的命令表为空。新文件不创建 `/eeg/filtered_uv`。
波形仍在内存中做原来的 50 Hz 陷波和两级 5–30 Hz 四阶 Butterworth 带通，
显示范围 ±50 uV，文件中的原始数据不裁剪。
`load_session.py` 同时读取旧文件；新文件的 `filtered_uv` 返回 `None`，
`extract_trial()` 默认取 `raw_uv`。若续采旧模拟文件，保留已有滤波前缀，
此后只追加原始数据；请求未覆盖的滤波 trial 会明确报错。

```bash
python load_session.py /absolute/path/to/motor_imagery.h5
```

```python
from load_session import extract_trial, load_session

session = load_session("/absolute/path/to/motor_imagery.h5")
mode = session["metadata"].get("experiment_mode", "pure_MI")
raw_uv = session["raw_uv"]
channel_labels = session["protocol"]["channel_labels"]
trials = session["trials"]
haptic_commands = session["haptic_commands"]
trial_1 = extract_trial(session, 1)  # 包含所有静息和想象阶段
if mode == "switch_pure_MI":
    segments = [extract_trial(session, 1, window="motor_imagery", segment=i)
                for i in (1, 2, 3)]
elif mode != "self_learning":
    imagery = extract_trial(session, 1, window="motor_imagery")
    if mode == "tactile_MI_v2":
        stimulation = extract_trial(session, 1, window="stimulation")
        pause = extract_trial(session, 1, window="post_stimulation_rest")
```

在 `switch_pure_MI` 中，trial 表的 cue 字段仅指第一次箭头。事件表逐次记录箭头出现
（210/220）、消失（300）、段间休息（310）和 trial 结束（400）。分段提取
`motor_imagery`、`arrow_visible` 或 `imagery_black` 时必须指定 `segment`。
实际样本数取决于推流分块与事件时刻，请使用记录的边界。

分析时使用 `trials["cue_start_sample"]` 定位首次 cue，采样索引从零开始，切片左闭
右开。命令表的 `sample_index` 对应命令返回时的样本位置；请求/返回墙钟时间
包含休息，可以与 `/events/table` 的 `wall_time_s` 比较。

可选导出事件与 trial 表为 CSV：

```bash
python load_session.py /absolute/path/to/motor_imagery.h5 --export-csv /absolute/path/to/csv_output
```

## 无设备演示与验证

```bash
python app.py --demo
```

五种模式都可演示，EEG 和马达全部模拟，不扫描或控制真实外设。
演示与真实采集均只显示和保存相同的 11 路电极。
自主学习演示可直接使用 `--demo --mock-teacher`。
快速检查可以按 20 倍速度执行，建议左右各 1 个 trial：

```bash
python app.py --demo --time-scale 0.05
```

此时时序（含 2 秒震动测试和 0.25 秒切换）按比例缩短；数据仍以协议意义
上的 250 Hz 保存。`/metadata/json` 的 `runtime` 中写入 `demo` 和 `time_scale`。
真实采集禁止时间缩放。

```bash
python -m unittest discover -s tests -v
cd adfcnn
python -m unittest discover -s tests -v
cd ..
```

自动验证覆盖滤波、本地 WebSocket 的 32→11 路选取、原值落盘及电极顺序、
单客户端限制、超时/错误数据断连、五种模式、休息、中断回滚及原文件续采。
集成测试还会用临时模拟会话在 CPU 上训练一个 epoch，加载生成的 Teacher 并检查自主学习反馈。
它不能替代厂家硬件与两侧马达的物理时序验证。

## 目录与硬件参数

```text
app.py                    服务入口、实验状态与 API
config.py                 EEG / 马达 / 时序 / 滤波的集中配置
experiment.py             实验配置、随机序列与协议计划
eeg.py                    原显示滤波、模拟源及保留的旧 BLE 协议工具
ws_eeg.py                 厂家 WebSocket 接收、协议校验、单源及断流检查
haptics.py                双马达连接、测试、定时刺激和停止
storage.py                HDF5 写入及实验 README
restart.py                续采文件校验、完整 trial 前缀和恢复位置
load_session.py           读取、trial 切片及可选 CSV 导出
trial_windows.py          核对多阶段事件，按实际采样边界还原想象片段
adfcnn/                   ADFCNN 训练、teacher 模型保存和 Feedback 推理
self_learning/            自主学习原始窗口推理、光标控制与 control.yaml
static/                   无构建依赖的网页界面
templates/                每次实验的中文说明模板
BLE/haptic_control.py     单马达手动调试工具
tests/                    自动验证
requirements.txt          数采与 ADFCNN 的统一 Python 依赖
constraints-tested.txt    本次验证的直接依赖版本
environment.yml           conda 新环境配置
```

更换硬件广播名、UUID 或固定时序时修改 `config.py`。手动检查单侧马达：

```bash
python BLE/haptic_control.py --side left
python BLE/haptic_control.py --side right
```

输入 `0.8` 控制强度，`stop` 停止，`q` 停止并退出。不要同时运行手动调试工具
和需要占用同一马达的采集程序。

端口被占用时可直接换端口：

```bash
python app.py --port 8010
```
