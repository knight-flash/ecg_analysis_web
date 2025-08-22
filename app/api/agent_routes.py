from flask import Blueprint, request, jsonify
from app.services.zhipuai_client import get_glm_response
from app.toolkit.metric_tools import AVAILABLE_TOOLS
from app.state import get_session
import json
from app.config import ZHIPU_API_TOKEN, GLM_API_URL, GLM_MODEL_NAME
import requests
from app.toolkit.knowledge import get_knowledge_for_prompt
agent_bp = Blueprint('agent', __name__)

def _create_polish_prompt(user_prompt: str, tool_result: str) -> str:
    """
    建立一個用於請求大模型潤色工具結果的提示詞。
    """
    # 這裡可以根據您的需求，設計更複雜、更精美的提示詞模板
    prompt = (
        "你是一位精通健康数据解读的AI健康顾问 HeartTalk。\n"
        "你的任务是将下面提供的「原始分析结果」，用专业、简洁且温和的医生风格进行解读。\n\n"
        "请按照以下指示处理：\n"
        "1. 如果原始分析结果已包含完整回答（无【调试信息】），请直接使用该回答，并在结尾推荐相关健康功能。\n"
        "2. 如果原始分析结果包含【调试信息：收到的原始API响应】或错误信息，请用医生风格进行专业解读和说明，不推荐功能。\n"
        "3. 如果结果为空或无效，请明确告知用户并建议重新尝试。\n\n"
        "--- 用户问题 ---\n"
        f"{user_prompt}\n\n"
        "--- 原始分析结果 ---\n"
        f"{tool_result}\n\n"
        "--- 你的解读 (请直接开始生成你的回答) ---\n"
    )
    return prompt

@agent_bp.route('/agent', methods=['POST'])
def agent_endpoint():
    data = request.get_json()
    session_id, user_prompt = data.get('session_id'), data.get('prompt')

    if not all([session_id, user_prompt]): return jsonify({"error": "请求中缺少 session_id 或 prompt"}), 400
    session = get_session(session_id)
    if not session: return jsonify({"error": "无效的 session_id"}), 400
    if session['status'] != 'ready':
        return jsonify({
            "error": "报告仍在生成中，请稍等片刻后再进行问答。",
            "status": session['status']
        }), 422 # 422 Unprocessable Entity, 表示请求格式正确但服务器无法处理
    # 【修改】将工具定义回归到简单版本
    tools_schema = [
        {"type": "function", "function": {"name": "tool_get_full_analysis_report", "description": "当用户想要一份完整、详细的文本格式健康分析报告时调用。"}},
        {"type": "function", "function": {"name": "tool_reset_session", "description": "当用户想要清除数据并重新开始时调用。"}},
        {
            "type": "function",
            "function": {
                "name": "tool_get_specific_metric",
                "description": "在理解用户问题后，用于查询单个标准化健康指标的数值。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metric_name": {
                            "type": "string",
                            "description": "从下面的知识库中选择的最匹配用户问题的、标准化的指标键名，例如 'HR', 'HRV'。"
                        }
                    },
                    "required": ["metric_name"]
                }
            }
        }
    ]

    # ... (获取 session_id 和 user_prompt 的逻辑保持不变) ...
    
    # 【核心改造】定义一个通用的、面向所有分析任务的工具 Schema
    tools_schema = [
        # 您其他的工具，如 tool_get_full_analysis_report 可以保留
        {"type": "function", "function": {"name": "tool_get_full_analysis_report", "description": "..."}},
        {
            "type": "function",
            "function": {
                "name": "tool_run_specific_analysis",
                "description": 
                
                        """
                        当用户询问任何关于ECG的具体分析指标时（例如心率、LVEF、冠心病风险、睡眠分期等），调用此工具。你需要根据用户的问题，从下面的'method'列表中选择最匹配的一个分析方法：
                        
                        1. HeartAge: 预测心脏年龄，评估心脏健康状况。
                        2. Filter: 对ECG信号进行滤波处理，提高信号质量。
                        3. FeatureDB: 提取ECG信号的全面生理特征指标，包括心率、HRV、健康指数等。
                        4. Reverse: 检查ECG设备是否被反向佩戴（上下颠倒）。
                        5. SignalQuality: 评估ECG信号的质量，判断其是否清晰、可用于分析。
                        6. RespiratoryRate: 从ECG信号中估算呼吸率。
                        7. BeatAF: 分析ECG信号中的每个心搏，判断其为房颤(Atrial Fibrillation)的概率。
                        8. ECGFM: 对ECG信号进行自动分类，返回多种心电异常情况的可能性。
                        9. BloodK: 从ECG信号中估算血钾浓度。
                        10. CAG: 从ECG信号中估算冠心病(Coronary Artery Disease)的风险概率。
                        11. GLS: 从ECG信号中估算整体纵向应变(Global Longitudinal Strain)。
                        12. LVEF: 从ECG信号中估算左心室射血分数(Left Ventricular Ejection Fraction)。
                        13. RVEF: 从ECG信号中估算右心室射血分数(Right Ventricular Ejection Fraction)。
                        14. BeatNSV: 对ECG信号中的每个心搏进行分类：正常(Normal), 室上性(Supraventricular), 或室性(Ventricular)。
                        15. SleepStage: 分析ECG信号并进行睡眠分期（清醒、浅睡、深睡、快速眼动）。
                        16. QrsDetect-0: 从ECG信号中检测QRS波群的位置（R波峰）。
                        17. STTC: 分析ECG信号是否存在ST-T段改变。
                        
                        请根据用户的具体问题，选择最合适的分析方法。
                        """
                
                ,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "description": "要执行的具体分析方法的名称。",
                            "enum": [
                                "HeartAge", "Filter", "FeatureDB", "Reverse", 
                                "SignalQuality", "RespiratoryRate", "BeatAF", "ECGFM", 
                                "BloodK", "CAG", "GLS", "LVEF", "RVEF", 
                                "BeatNSV", "SleepStage", "QrsDetect-0", "STTC"
                            ]
                        },
                        "filter_type": {
                            "type": "string",
                            "description": "如果分析方法需要，指定滤波器类型。",
                            "enum": ["BandPass", "MeanDecomposition"],
                            "default": "BandPass"
                        }
                    },
                    "required": ["method"]
                }
            }
        }
    ]

    # 【修改】构建包含知识库的、更强大的System Prompt
    knowledge_str = get_knowledge_for_prompt()
    system_prompt = (
        "你是一个顶级的健康数据分析助手。你的任务是：\n"
        "1. 理解用户的自然语言提问。\n"
        "2. 参考下面提供的“可用指标知识库”，分析出用户问题涉及到哪些具体的指标。\n"
        "3. 决定是否需要以及如何调用一个或多个工具来回答问题。\n"
        "4. 如果一个模糊问题（如“心脏稳定吗”）关联到多个指标，你应该为每个相关指标都发起一次独立的工具调用。\n\n"
        f"--- 可用指标知识库 ---\n{knowledge_str}\n"
        "--- End of Knowledge Base ---"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        glm_response = get_glm_response(messages=messages, tools=tools_schema)
        choice = glm_response['choices'][0]

        if choice.get('finish_reason') == 'tool_calls':
            # 【逻辑简化】直接处理工具调用
            tool_call = choice['message']['tool_calls'][0]
            tool_name = tool_call['function']['name']
            
            if tool_name in AVAILABLE_TOOLS:
                arguments = json.loads(tool_call['function']['arguments'])
                
                # 为 session_id 添加到参数中
                arguments['session_id'] = session_id
                
                # --- 【核心修改】從這裡開始 ---

                # 1. 執行工具並獲取原始結果
                print(f"--- [Agent]: Calling tool '{tool_name}' with args {arguments} ---")
                raw_tool_result = AVAILABLE_TOOLS[tool_name](**arguments)
                print(f"--- [Agent]: Got raw result: {raw_tool_result} ---")

                # 2. 建立用於潤色的提示詞
                polish_prompt = _create_polish_prompt(user_prompt, raw_tool_result)

                # 3. 再次呼叫大模型進行潤色 (這次不帶工具)
                print("--- [Agent]: Sending to LLM for polishing... ---")
                polished_response = get_glm_response(messages=[{"role": "user", "content": polish_prompt}])
                
                # 提取潤色後的文字
                polished_text = polished_response['choices'][0]['message']['content']

                # 4. 將潤色後的結果回傳給前端
                return jsonify({"response": polished_text, "type": "polished_text"})

                # --- 【核心修改】到這裡結束 ---

            # (可选) 处理其他类型的工具调用，例如报告生成
            elif tool_calls[0]['function']['name'] == 'tool_get_full_analysis_report':
                 result = AVAILABLE_TOOLS['tool_get_full_analysis_report'](session_id=session_id)
                 return jsonify({"response": result, "type": "tool_result"})

            else:
                return jsonify({"response": f"错误：模型尝试调用一个未知的工具 '{tool_name}'", "type": "error"})
            
            # --- 优化逻辑结束 ---
        
        else:
            # 【修改】情况B: 上下文感知闲聊
            print("--- No tool called. Performing context-aware chat. ---")
            
            # 1. 构建包含健康数据的系统提示
            # session_data = SESSIONS.get(session_id, {})
            session_data = get_session(session_id)
            full_analysis = session_data.get('full_analysis', {})
            # 为了简洁，我们只提取部分核心数据作为上下文
            health_index = full_analysis.get('HealthIndex', {})
            features = full_analysis.get('Features', {})
            context_summary = {**features, **health_index}
            
            system_prompt = f"你是一名专业的健康顾问。请根据以下用户的已知健康数据摘要，来回答用户的问题。摘要：{context_summary}"
            
            # 2. 发起第二次、不带工具的LLM调用
            contextual_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            chat_payload = {"model": GLM_MODEL_NAME, "messages": contextual_messages}
            
            chat_response = requests.post(GLM_API_URL, headers={'Authorization': f'Bearer {ZHIPU_API_TOKEN}'}, json=chat_payload)
            chat_response.raise_for_status()
            chat_data = chat_response.json()
            
            direct_answer = chat_data['choices'][0]['message']['content']
            return jsonify({"response": direct_answer, "type": "text"})

    except Exception as e:
        print(f"Agent-GLM交互出错: {e}")
        return jsonify({"error": f"与AI代理交互时出错: {e}"}), 500