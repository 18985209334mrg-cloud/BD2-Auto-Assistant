"""一键构建 Windows 绿色免安装 Release 包（PyInstaller --onedir + 自动拷贝可热重载配置与模板 + 打包 ZIP）。

用法：
    .venv\\Scripts\\python.exe build_release.py
输出：
    release/BD2_Auto_Assistant_Win64.zip（可直接上传至 GitHub Releases）
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile

APP_NAME = "BD2_Auto_Assistant"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(PROJECT_ROOT, "dist")
BUILD_DIR = os.path.join(PROJECT_ROOT, "build")
RELEASE_DIR = os.path.join(PROJECT_ROOT, "release")
OUT_APP_DIR = os.path.join(DIST_DIR, APP_NAME)
OUT_ZIP_PATH = os.path.join(RELEASE_DIR, f"{APP_NAME}_Win64.zip")


def main() -> None:
    # 清理旧的构建缓存
    for d in (BUILD_DIR, OUT_APP_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        APP_NAME,
        # 收集 RapidOCR 内置的 ONNX 模型与配置文件
        "--collect-data",
        "rapidocr_onnxruntime",
        "--collect-binaries",
        "onnxruntime",
        # 显式包含动态依赖，避免打包后缺失模块
        "--hidden-import",
        "PIL._tkinter_finder",
        "--hidden-import",
        "rapidocr_onnxruntime",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "mss",
        os.path.join(PROJECT_ROOT, "main.py"),
    ]

    print("[1/3] 正在运行 PyInstaller 打包...")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    print("[2/3] 正在拷贝可热重载的 pipeline / assets / 说明文档到同级目录...")
    for folder in ("pipeline", os.path.join("assets", "templates")):
        src = os.path.join(PROJECT_ROOT, folder)
        dst = os.path.join(OUT_APP_DIR, folder)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    for fname in ("README.md", "LICENSE"):
        src_f = os.path.join(PROJECT_ROOT, fname)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(OUT_APP_DIR, fname))

    # 额外附带一个中文使用说明快捷提示，方便下载者一眼看懂
    guide_txt = (
        "=== BD2 Auto Assistant（棕色尘埃2 自动化助手）绿色免安装版 ===\r\n\r\n"
        "1. 直接双击 BD2_Auto_Assistant.exe 即可启动（无需安装 Python）。\r\n"
        "2. 如果《棕色尘埃2》是以管理员权限运行的，请右键 BD2_Auto_Assistant.exe -> 以管理员身份运行。\r\n"
        "3. 启动后会自动扫描显示器、DPI 与黑边；中途换分辨率可点顶部【🔍 扫描校准】。\r\n"
        "4. 快捷键：F8 开始/暂停 | F9 停止 | Alt+Q 退出 | 鼠标甩至屏幕最左上角急停。\r\n"
        "5. 新增任务：将新 JSON 放入 pipeline 文件夹后点击顶部【↻ 重载配置】即可热更新。\r\n"
    )
    with open(os.path.join(OUT_APP_DIR, "使用说明.txt"), "w", encoding="utf-8") as f:
        f.write(guide_txt)

    print("[3/3] 正在压缩生成 GitHub Release 发布包...")
    os.makedirs(RELEASE_DIR, exist_ok=True)
    if os.path.exists(OUT_ZIP_PATH):
        os.remove(OUT_ZIP_PATH)

    with zipfile.ZipFile(OUT_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root_dir, _dirs, files in os.walk(OUT_APP_DIR):
            for file in files:
                abs_path = os.path.join(root_dir, file)
                rel_path = os.path.relpath(abs_path, DIST_DIR)
                zf.write(abs_path, rel_path)

    size_mb = os.path.getsize(OUT_ZIP_PATH) / (1024 * 1024)
    print(f"构建完成！绿色版目录：{OUT_APP_DIR}")
    print(f"Release 压缩包：{OUT_ZIP_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
