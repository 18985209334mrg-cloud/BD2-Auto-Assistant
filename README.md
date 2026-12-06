# BD2 Auto Assistant（棕色尘埃2 PC 自动化助手）

一款参考 **MaaFramework / MFABD2** 理念构建的《棕色尘埃2》（BrownDust II）PC 端开源视觉自动化控制台，支持声明式 JSON Pipeline、本地离线 OCR 找字、多显示器与黑边自动校准、以及后台不抢鼠标/不扰办公运行。

## 核心特性

- **MFABD2 风格三栏暗色仪表盘**：顶部多方案标签切换、左栏节点独立勾选与实时匹配度预览、中栏动态参数/校准面板、右栏全高时间轴日志。
- **开机 PC 自动扫描与多屏黑边校准**：自动枚举显示器与 Per-Monitor DPI，自动检测 16:10 / 21:9 带鱼屏与窗口黑边并按有效画面区精准映射点击坐标，自动预警 Windows UIPI 提权冲突。
- **OpenCV 模板 + 离线 RapidOCR 双引擎**：平时优先极速 OpenCV 模板匹配（`<5ms`），新环境未命中时自动触发纯 CPU 本地离线 OCR 寻字点击与图标全屏多尺度自学习。
- **后台运行 & 零工作干扰**：
  - 支持 `PrintWindow` 后台直抓（游戏窗口被遮挡仍可识别，勿最小化）；
  - 点击方式支持 `SendMessage 后台` / `PostMessage 后台` / `SendInput 前台兼容` 自由切换；
  - 跑图冲刺默认采用 **后台点击冲刺靴（零键盘事件）**，同时支持后台窗口按键与仅前台按键，绝不干扰日常打字办公。
- **零代码扩展多任务**：内置「主线剧情全自动 (`main_quest.json`)」与「商店自动砍价循环 (`bargain_loop.json`)」，将新任务 JSON 放入 `pipeline/` 后点「↻ 重载配置」即可热更新。
- **5 重安全保险与全局热键**：同节点死循环自愈/熔断、3 连败保护、非战斗静止兜底、90 秒无推进报警；支持 `F8` 启停、`F9` 停止、`Alt+Q` 退出、鼠标甩至屏幕最左上角急停。

## 目录结构

```text
BD2_MainQuest_Auto/
├── main.py                  # 程序入口（Per-Monitor DPI 感知）
├── 启动脚本.bat              # Windows 无黑框快捷启动器
├── requirements.txt         # Python 依赖清单
├── core/
│   ├── controller.py        # Win32 窗口识别、PrintWindow/MSS 截屏、前后台键鼠控制
│   ├── scanner.py           # 多显示器/DPI/黑边/UIPI 权限自动扫描与校准档案
│   ├── recognizer.py        # OpenCV 抗强光/雪地模板匹配与全屏多尺度兜底
│   ├── ocr_engine.py        # 本地离线 RapidOCR 懒加载封装
│   ├── pipeline_engine.py   # MAA 风格声明式 JSON 管线执行引擎
│   └── config_store.py      # 用户配置持久化
├── gui/
│   └── app.py               # Tkinter 三栏暗色控制台主界面
├── pipeline/
│   ├── main_quest.json      # 主线剧情全自动管线
│   └── bargain_loop.json    # 商店自动砍价循环管线
├── assets/templates/        # 1280×720 归一化 UI 模板资源
└── mcp_server.py            # 可选：本地 MCP Server（供 AI 助手实时调试游戏画面）
```

## 快速开始

### 方式一：绿色免安装版（推荐，无需安装 Python）

1. 前往右侧 **[Releases](../../releases)** 页面下载最新 `BD2_Auto_Assistant_Win64.zip` 并解压；
2. 直接双击 `BD2_Auto_Assistant.exe` 即可启动（如游戏以管理员权限运行，请右键选择 **以管理员身份运行**）。

### 方式二：源码运行（Windows 10/11 + Python 3.10+）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

直接双击 `启动脚本.bat` 或运行 `.\.venv\Scripts\python.exe main.py`。

> 自行打包绿色版：运行 `.\.venv\Scripts\python.exe build_release.py`，会在 `release/` 生成 `BD2_Auto_Assistant_Win64.zip`。

启动后软件会自动扫描显示器、DPI 与游戏窗口；点击顶部 **「🔍 扫描校准」** 可随时重新校准，按 `F8` 开始/暂停任务。

## 免责声明

本项目仅供计算机视觉、OpenCV/OCR 与 Windows GUI 自动化技术学习与交流使用，完全基于屏幕图像识别与标准窗口输入，不读取、不修改任何游戏内存或封包。使用本项目产生的一切风险由使用者自行承担。

## License

[MIT License](LICENSE)
