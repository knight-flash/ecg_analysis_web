import base64
import io
import uuid
import time
import threading

import numpy as np
import requests
from flask import Blueprint, request, jsonify
import json
from PIL import Image

# 从我们自己的模块中导入所需的内容
from app.utils.data_processor import process_ecg_signal_from_file
from app.state import get_session, set_session, update_session_status
from app.config import HEARTVOICE_API_URL, TARGET_SAMPLING_RATE, ECGECHO_API_URL
from app.services.zhipuai_client import get_glm_response
from app.api.agent_routes import remove_think_block
# 创建一个名为 'analysis' 的蓝图
analysis_bp = Blueprint('analysis', __name__)


def _generate_report_and_update_status(session_id: str):
    """
    这是一个在后台线程中运行的函数。
    它负责调用LLM生成报告，并在完成后更新会话状态。
    """
    print(f"[{time.strftime('%H:%M:%S')}] 后台报告生成任务已启动，会话ID: {session_id}")
    
    # 使用 with 语句确保即使发生错误，也能安全地访问会话
    try:
        # 1. 准备数据...
        # 【新增】需要先从 Redis 获取 session 数据来准备 prompt
        session = get_session(session_id)
        if not session:
            print(f"[{time.strftime('%H:%M:%S')}] 错误：后台任务无法找到会话 {session_id}")
            return
        
        full_api_data = session['full_analysis']
        # 在这里可以构建一个更详细的prompt，利用我们之前创建的知识库
        prompt = (
            "你是一名专业的心脏健康数据分析师HeartTalk。请根据以下提供的心电图（ECG）详细分析数据，"
            f"当前的时间是{time.strftime('%Y-%m-%d %H:%M:%S')}，"
            "你的任务是根据下面提供的「分析数据摘要」，严格按照「输出格式说明」为用户生成一份健康总结报告。\n\n"
            
            "--- 输出格式说明 ---\n"
            "报告必须包含三个一级标题，并且严格使用Markdown加粗格式：\n"
            "1. `### 核心指标展示`\n"
            "2. `### 健康状况评估`\n"
            "3. `### 总体健康建议`\n\n"
            
            "在「核心指标展示」标题下，使用以下格式进行阐述：\n"

            "`**指标名称**：一句话总结（指标名称指数为XX.XX，处于XX水平，可选的补充说明）。`\n\n"

            "在「健康状况评估」标题下，对每个健康指标，使用以下格式进行阐述：\n"
            "`**指标名称**：一句话总结（指标名称指数为XX.XX，处于XX水平，可选的补充说明）。`\n\n"
            
            "在「总体健康建议」标题下，针对不同方面，使用以下格式给出具体建议：\n"
            "`**建议类别**：具体的建议内容。`\n\n"

            f"--- 分析数据摘要 ---\n{json.dumps(full_api_data, indent=2, ensure_ascii=False)}"
        )
        
               # 2. 调用LLM服务
        report_data = get_glm_response(messages=[{"role": "user", "content": prompt}])
        report_text = report_data['choices'][0]['message']['content']
        report_text = remove_think_block(report_text)
        # 3. 【关键】使用新的辅助函式一次性更新状态和报告
        update_session_status(session_id, 'ready', report_content=report_text)
        
        print(f"[{time.strftime('%H:%M:%S')}] 报告已生成，会话 {session_id} 状态更新为 'ready'")

    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] 后台报告生成失败 for session {session_id}: {e}")
        # 如果发生错误，也使用辅助函式更新状态
        error_report = f"AI报告生成失败，错误信息: {e}"
        update_session_status(session_id, 'error', report_content=error_report)


def video_tensor_to_gif_base64(video_tensor, duration=125, fps=8):
    # 1. 转 numpy 并调整维度
    video_np = np.array(video_tensor)
    video_np = np.squeeze(video_np, axis=0)
    video_np = np.transpose(video_np, (1, 2, 3, 0))  # (C,T,H,W)->(T,H,W,C)

    num_frames = video_np.shape[0]

    # 2. 归一化
    pixel_min, pixel_max = video_np.min(), video_np.max()
    if pixel_max != pixel_min:
        video_np = (video_np - pixel_min) / (pixel_max - pixel_min)
    else:
        video_np = np.clip(video_np, 0, 1)

    # 3. 把每一帧转成 PIL.Image
    frames = []
    for i in range(num_frames):
        frame = (video_np[i] * 255).astype(np.uint8)  # 还原到 0-255
        frames.append(Image.fromarray(frame))

    # 4. 存到 BytesIO
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0
    )
    buf.seek(0)

    # 5. 转成 Base64 字符串
    gif_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    buf.close()

    return gif_base64

@analysis_bp.route('/analyze', methods=['POST'])
def analyze_ecg():
    """
    接收文件，进行分析，启动后台报告生成，并立即返回初始数据。
    """
    if 'file' not in request.files:
        return jsonify({"error": "未找到文件部分"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400

    try:
        # 步骤1: 调用数据处理模块处理文件
        resampled_signal, playback_waveform = process_ecg_signal_from_file(file.stream)
        
        # 步骤2: 调用外部HeartVoice API获取专业分析数据 (这部分保持不变)
        api_payload = {'ecgData': resampled_signal.tolist(), 'ecgSampleRate': TARGET_SAMPLING_RATE, 'method': 'FeatureDB'}
        response = requests.post(url=HEARTVOICE_API_URL, headers={'Content-Type': 'application/json'}, json=api_payload)
        response.raise_for_status()
        response_data_from_api = response.json()
        
        if response_data_from_api.get('code') != 200:
            raise Exception(f"HeartVoice API返回错误: {response_data_from_api.get('msg')}")
        
        full_api_data = response_data_from_api.get('data', {})

        #步骤2.1: 调用外部ECGECHO API获取心脏超声gif
        api_payload_ecgecho = {'ecgData': resampled_signal.tolist(), 'ecgSampleRate': TARGET_SAMPLING_RATE}
        response_ecgecho = requests.post(url=ECGECHO_API_URL, headers={'Content-Type': 'application/json'}, json=api_payload_ecgecho)
        response_ecgecho.raise_for_status()
        response_data_from_ecgecho = response_ecgecho.json()


        gif_binary=video_tensor_to_gif_base64(response_data_from_ecgecho['ECG-ECHO'])



        # 步骤3: 创建会话并存入 Redis
        session_id = str(uuid.uuid4())
        initial_session_data = {
            'status': 'generating_report',
            'full_analysis': full_api_data,
            'report': None,
            # 【关键新增】将重采样后的 ECG 信号存入会话，供后续工具调用
            'ecg_signal': resampled_signal.tolist() 
        }
        set_session(session_id, initial_session_data)
        # 步骤4: 启动后台线程来异步生成报告
        report_thread = threading.Thread(
            target=_generate_report_and_update_status,
            args=(session_id,)
        )
        report_thread.start() # 线程启动后，主程序继续执行，不会等待

        # 步骤5: 提取仪表盘所需指标并立即返回给前端
        health_index = full_api_data.get('HealthIndex', {})
        dashboard_metrics = {
            'HR': full_api_data.get('Features', {}).get('HR'),
            'Pressure': health_index.get('Pressure'),
            'HRV': health_index.get('HRV'),
            'Emotion': health_index.get('Emotion'),
            'Fatigue': health_index.get('Fatigue'),
            'Vitality': health_index.get('Vitality')
        }

        print(f"[{time.strftime('%H:%M:%S')}] 已为会话 {session_id} 返回初始响应，报告正在后台生成。")
        
        return jsonify({
            'session_id': session_id,
            'status': 'generating_report',
            'waveform': playback_waveform.tolist(),
            'gif_binary':gif_binary,
            'initialAnalysis': {k: (float(v) if v is not None and not isinstance(v, str) else v) for k, v in dashboard_metrics.items()},
        })

    except Exception as e:
        print(f"处理文件时出错: {e}")
        return jsonify({"error": f"处理文件时出现未知错误: {str(e)}"}), 500


@analysis_bp.route('/session-status/<session_id>', methods=['GET'])
def get_session_status(session_id):
    session = get_session(session_id) # <-- 使用 get_session 从 Redis 读取
    if not session:
        return jsonify({"error": "会话不存在或已过期"}), 404
    
    print(f"[{time.strftime('%H:%M:%S')}] 前端查询会话 {session_id} 状态: {session['status']}")
    
    return jsonify({
        "session_id": session_id,
        "status": session['status'],
        "report": session.get('report')
    })