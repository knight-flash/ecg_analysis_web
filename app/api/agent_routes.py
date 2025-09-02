from flask import Blueprint, request, jsonify
from app.services.zhipuai_client import get_glm_response
from app.toolkit.metric_tools import AVAILABLE_TOOLS
from app.state import get_session
import json
from app.config import ZHIPU_API_TOKEN, GLM_API_URL, GLM_MODEL_NAME
import requests
from app.toolkit.knowledge import get_knowledge_for_prompt
agent_bp = Blueprint('agent', __name__)
import re

def remove_think_block(text: str) -> str:
    """
    使用正则表达式移除LLM输出中的 <think>...</think> 思考过程块。

    Args:
        text: 从LLM收到的原始 content 字符串。

    Returns:
        移除了 <think> 块并清理了前后多余空白的干净字符串。
    """
    if not isinstance(text, str):
        return ""
        
    # 正则表达式模式：
    # <think>  - 匹配开始标签
    # .*?      - 非贪婪地匹配任何字符（包括换行符）
    # </think> - 匹配结束标签
    # \s* - 匹配</think>标签后可能存在的任意空白字符（包括换行）
    pattern = r"<think>.*?</think>\s*"
    
    # re.DOTALL 标志让 '.' 可以匹配换行符，这对于多行的<think>块至关重要
    sanitized_text = re.sub(pattern, "", text, flags=re.DOTALL)
    
    # 最后使用 strip() 移除结果字符串前后可能存在的空白
    return sanitized_text.strip()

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
            # --- 【针对新模型格式的修正逻辑】从这里开始 ---

            # 1. 安全地获取 message 对象和 content 字符串
            message = choice.get('message', {})
            content_str = message.get('content', '')
            tool_calls_list = None # 初始化 tool_calls_list

            # 2. 检查 content 字符串中是否包含内嵌的JSON
            # 我们通过寻找 "think" 标签的结束位置来定位JSON的开始
            json_start_index = content_str.find('</think>')
            if json_start_index != -1:
                # 提取思维链之后的部分，这应该是JSON字符串
                # 加2是为了跳过 \n 和 { 之前的空格
                json_str_part = content_str[json_start_index + len('</think>'):].strip()
                try:
                    # 3. 解析内嵌的JSON字符串
                    inner_data = json.loads(json_str_part)
                    
                    # 4. 从解析后的数据中，沿着 delta -> tool_calls 路径提取工具调用列表
                    tool_calls_list = inner_data.get('delta', {}).get('tool_calls')
                    print(f"--- [Agent DEBUG]: Successfully extracted tool_calls from inner JSON. ---")

                except json.JSONDecodeError as e:
                    print(f"--- [Agent ERROR]: Failed to decode inner JSON from content: {e} ---")
                    return jsonify({"error": "AI模型返回了无法解析的工具调用格式。"}), 500
            else:
                # 作为备用方案，如果格式变了，尝试从顶层直接获取（保持兼容性）
                tool_calls_list = message.get('tool_calls')


            # 5. 检查最终是否成功获取到 tool_calls_list
            if not tool_calls_list:
                print(f"--- [Agent ERROR]: Could not find 'tool_calls' in the response. Full message: {message} ---")
                return jsonify({"error": "AI模型返回了异常的工具调用格式，未能找到工具调用信息。"}), 500

            # --- 从这里开始，后续的逻辑与上一版的修正方案完全相同 ---
            #    因为我们已经成功地将 tool_calls_list 提取出来了

            tool_call = tool_calls_list[0]
            tool_name = tool_call.get('function', {}).get('name')
            
            if not tool_name:
                return jsonify({"error": "AI模型返回的工具调用中缺少函数名称。"}), 500

            print(f"--- [Agent]: Model decided to call tool: '{tool_name}' ---")

            if tool_name in AVAILABLE_TOOLS:
                try:
                    # 注意：这里的 arguments 也是一个JSON字符串，需要再次解析
                    arguments_str = tool_call.get('function', {}).get('arguments', '{}')
                    arguments = json.loads(arguments_str)
                    arguments['session_id'] = session_id

                    print(f"--- [Agent]: Calling tool '{tool_name}' with args {arguments} ---")
                    raw_tool_result = AVAILABLE_TOOLS[tool_name](**arguments)
                    print(f"--- [Agent]: Got raw result: {raw_tool_result} ---")

                    polish_prompt = _create_polish_prompt(user_prompt, str(raw_tool_result))
                    print("--- [Agent]: Sending to LLM for polishing... ---")
                    polished_response = get_glm_response(messages=[{"role": "user", "content": polish_prompt}])
                    polished_text = polished_response['choices'][0]['message']['content']
                    polished_text = remove_think_block(polished_text)

                    return jsonify({"response": polished_text, "type": "polished_text"})

                except json.JSONDecodeError as e:
                    return jsonify({"error": f"AI模型为工具 '{tool_name}' 提供了无效的参数格式: {e}"}), 500
                except Exception as tool_exc:
                    print(f"--- [Agent ERROR]: Tool '{tool_name}' execution failed: {tool_exc} ---")
                    return jsonify({"error": f"执行工具 '{tool_name}' 时内部出错。"}), 500
            else:
                return jsonify({"response": f"错误：模型尝试调用一个未知的工具 '{tool_name}'", "type": "error"}), 500

            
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
            
            direct_answer = remove_think_block(chat_data['choices'][0]['message']['content'])
            return jsonify({"response": direct_answer, "type": "text"})

    except Exception as e:
        print(f"Agent-GLM交互出错: {e}")
        return jsonify({"error": f"与AI代理交互时出错: {e}"}), 500