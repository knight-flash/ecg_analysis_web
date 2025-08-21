# /www/wwwroot/ecg_analysis_backend/isolated_test.py
import subprocess
import sys
import os
import json

def final_test():
    print("--- 开始独立的子进程测试 ---")

    # 1. 定义路径
    project_root = os.getcwd()
    target_script_path = os.path.join(project_root, 'echo_script.py') # 原来是 'mcp-server-heartvoice/server.py'
    # ------------------------
    mcp_server_script_path = target_script_path # 为了让后续代码能运行
    python_executable = sys.executable # 使用当前虚拟环境的python

    # 2. 准备一个硬编码的指令
    # 注意：这里的file_path我们用一个不存在的假路径，因为我们只想测试进程能否启动和响应
    command_dict = {
        "tool": "mcp_heartvoice__predict_heart_age_from_file",
        "id": "isolated-test-123",
        "params": {"file_path": "/tmp/fake_file.json"}
    }
    command_str = json.dumps(command_dict) + '\n'

    print(f"[*] Python 解释器: {python_executable}")
    print(f"[*] 子进程 CWD 将被设置为: {project_root}")
    print(f"[*] 将要执行的脚本: {mcp_server_script_path}")
    print(f"[*] 发送的指令: {command_str.strip()}")

    # 3. 启动子进程 (关键：cwd 设置为 project_root)
    process = subprocess.Popen(
        [python_executable, "-u", mcp_server_script_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        cwd=project_root  # <-- 使用项目根目录作为 CWD
    )

    # 4. 通信并获取结果
    stdout, stderr = process.communicate(input=command_str, timeout=60)

    # 5. 打印结果
    print("\n--- 子进程执行完毕 ---")
    print(f"[*] 退出码: {process.returncode}")
    print(f"[*] 标准输出 (stdout):\n---\n{stdout.strip()}\n---")
    print(f"[*] 标准错误 (stderr):\n---\n{stderr.strip()}\n---")

if __name__ == "__main__":
    final_test()