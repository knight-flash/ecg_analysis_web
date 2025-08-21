# /www/wwwroot/ecg_analysis_backend/echo_script.py
import sys
import time

# 向 stderr 打印日志，这样不会影响 stdout 的捕获
print("--- [ECHO子进程]: 我已启动，正在等待 stdin... ---", file=sys.stderr)

try:
    # 从标准输入读取一行数据
    input_line = sys.stdin.readline()

    print(f"--- [ECHO子进程]: 我从 stdin 读到了数据，长度为 {len(input_line)} ---", file=sys.stderr)

    # 将读到的数据原样写回标准输出
    sys.stdout.write(input_line)
    sys.stdout.flush() # 确保立即发送

    print("--- [ECHO子进程]: 我已将数据写回 stdout，即将退出。 ---", file=sys.stderr)

except Exception as e:
    print(f"--- [ECHO子进程]: 出现异常: {e} ---", file=sys.stderr)