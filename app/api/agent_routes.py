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

def _get_formatted_tool_list_string(schema: list) -> str:
    """
    从 tools_schema 中解析出面向用户的、格式化的功能列表字符串。
    【增强版】: 无论 description 字符串中是否有换行符，都能正确解析。
    """
    try:
        analysis_tool_schema = next(
            (tool for tool in schema if tool.get("function", {}).get("name") == "tool_run_specific_analysis"), 
            None
        )
        if not analysis_tool_schema:
            return "当前没有可用的具体分析功能。"

        description_str = analysis_tool_schema.get("function", {}).get("description", "")
        available_methods = analysis_tool_schema.get("function", {}).get("parameters", {}).get("properties", {}).get("method", {}).get("enum", [])
        
        descriptions_map = {}

        # --- 【核心修改】 ---
        # 使用正则表达式分割字符串。它会查找一个方法名（通常以大写字母开头）
        # 后跟一个冒号的模式作为每个条目的起点。
        # 例如，它会把 "HeartAge:...Filter:..." 分割成 ["HeartAge:...", "Filter:..."]
        
        # 为了更准确地匹配，我们直接用 enum 里的方法名来构建分割模式
        # 这会生成一个像 (Filter|FeatureDB|Reverse|...) 这样的模式
        split_pattern = '|'.join(available_methods)
        # 使用 re.split 来分割，它会保留分割符
        entries = re.split(f'({split_pattern})', description_str)
        
        # 将分割后的列表重新组合成 '方法名: 描述' 的形式
        full_entries = []
        for i in range(1, len(entries), 2):
            # entries[i] 是方法名, entries[i+1] 是描述
            full_entries.append(entries[i] + entries[i+1])

        # --- 【修改结束】 ---

        for line in full_entries: # 现在我们遍历的是正确分割后的条目
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(':', 1)
            if len(parts) == 2:
                method_name = parts[0].strip()
                method_desc = parts[1].strip()
                if method_name in available_methods:
                    descriptions_map[method_name] = method_desc

        formatted_lines = []
        for method in available_methods:
            if method in descriptions_map:
                # 在每个条目后手动添加一个换行符，以增加间距
                formatted_lines.append(f"- **{method}**: {descriptions_map[method]}\n")
        
        return "".join(formatted_lines) # 使用 "" 连接，因为我们已经在每行末尾加了\n

    except Exception as e:
        print(f"--- [ERROR] Failed to parse tool schema: {e} ---")
        return "无法加载功能列表。"
def _generate_fallback_response(schema: list) -> dict:
    """
    生成一个标准的、可直接 jsonify 的回退响应字典。
    """
    # 调用第一步的函数来获取功能列表
    formatted_list_str = _get_formatted_tool_list_string(schema)
    
    # 构建最终的用户消息
    final_message = (
        "抱歉，我暂时还无法处理您的这个请求。\n\n"
        "不过，您可以尝试以下我支持的核心功能：\n"
        f"{formatted_list_str}"
    )
    
    # 返回符合API规范的字典
    return {
        "response": final_message,
        "type": "text"  # 使用'text'类型，因为这是一个普通的文本消息
    }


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
        "请严格按照以下指示处理：\n"
        "1. 如果原始分析结果已包含完整回答（无【调试信息】），请在解读的结尾，根据「功能推荐格式」推荐3个相关的后续分析功能，推荐的功能和完整回答里的提到的疾病或指标要相关。\n"
        "2. 如果原始分析结果包含【调试信息】，请用医生风格进行专业解读和说明，如果有异常，请把异常信息略过，只分析没有异常的信息。\n"
        "3. 如果结果为空或无效，请明确告知用户并建议重新尝试。\n\n"

        "--- 功能推荐格式 ---\n"
        "当需要推荐功能时，必须严格遵循以下格式：\n"
        "1. 在解读正文结束后，另起一个新段落。\n"
        "2. 以“你可以问我：”作为这个新段落的开头。\n"
        "3. 紧接着，使用Markdown无序列表（即在每句话前加 `- `）来列出推荐的问题。\n"
        "4. 其中有一个是引导问这个是什么，一个是提供健康建议，后一个提供功能列表里与原始分析结果最相关的分析功能（但不能是已经使用的方法）。\n"
        "5. 每一个推荐的问题都是一个用户可以直接复制的、完整的句子，并且各占一行。\n\n"


        "--- 可推荐的功能列表 (method list) ---\n"
        # 这里可以保留或简化您的功能列表，因为它主要是给模型参考的
        """
                        1. HeartAge: 预测心脏年龄，评估心脏健康状况。
                        2. Filter: 对ECG信号进行滤波处理，提高信号质量。
                        3. FeatureDB: 提取ECG信号的全面生理特征指标，包括心率、HRV、健康指数等。
                        4. Reverse: 检查ECG设备是否被反向佩戴（上下颠倒）。
                        5. SignalQuality: 评估ECG信号的质量，判断其是否清晰、可用于分析。
                        6. RespiratoryRate: 从ECG信号中估算呼吸率。
                        7. BeatAF: 分析ECG信号中的每个心搏，判断其为房颤(Atrial Fibrillation)的概率。
                        
                        9. BloodK: 从ECG信号中估算血钾浓度。
                        10. CAG: 从ECG信号中估算冠心病(Coronary Artery Disease)的风险概率。
                        11. GLS: 从ECG信号中估算整体纵向应变(Global Longitudinal Strain)。
                        12. LVEF: 从ECG信号中估算左心室射血分数(Left Ventricular Ejection Fraction)。
                        13. RVEF: 从ECG信号中估算右心室射血分数(Right Ventricular Ejection Fraction)。
                        14. BeatNSV: 对ECG信号中的每个心搏进行分类：正常(Normal), 室上性(Supraventricular), 或室性(Ventricular)。
                       
                        16. QrsDetect-0: 从ECG信号中检测QRS波群的位置（R波峰）。
                        17. STTC: 分析ECG信号是否存在ST-T段改变。
        """
        "\n--- 功能列表结束 ---\n\n"
        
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
                        
                        HeartAge: 预测心脏年龄，评估心脏健康状况。
                        Filter: 对ECG信号进行滤波处理，提高信号质量。
                        FeatureDB: 提取ECG信号的全面生理特征指标，包括心率、HRV、健康指数等。
                        Reverse: 检查ECG设备是否被反向佩戴（上下颠倒）。
                        SignalQuality: 评估ECG信号的质量，判断其是否清晰、可用于分析。
                        RespiratoryRate: 从ECG信号中估算呼吸率。
                        BeatAF: 分析ECG信号中的每个心搏，判断其为房颤(Atrial Fibrillation)的概率。
                                
                        BloodK: 从ECG信号中估算血钾浓度。
                        CAG: 从ECG信号中估算冠心病(Coronary Artery Disease)的风险概率。
                        GLS: 从ECG信号中估算整体纵向应变(Global Longitudinal Strain)。
                        LVEF: 从ECG信号中估算左心室射血分数(Left Ventricular Ejection Fraction)。
                        RVEF: 从ECG信号中估算右心室射血分数(Right Ventricular Ejection Fraction)。
                        BeatNSV: 对ECG信号中的每个心搏进行分类：正常(Normal), 室上性(Supraventricular), 或室性(Ventricular)。

                        QrsDetect-0: 从ECG信号中检测QRS波群的位置（R波峰）。
                        STTC: 分析ECG信号是否存在ST-T段改变。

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
            message = choice.get('message', {})
            content_str = message.get('content', '')
            tool_calls_list = None
            
            # (解析 content_str 以获取 tool_calls_list 的逻辑保持不变)
            json_start_index = content_str.find('</think>')
            if json_start_index != -1:
                json_str_part = content_str[json_start_index + len('</think>'):].strip()
                try:
                    inner_data = json.loads(json_str_part)
                    tool_calls_list = inner_data.get('delta', {}).get('tool_calls')
                    print(f"--- [Agent DEBUG]: Successfully extracted tool_calls from inner JSON. ---")
                except json.JSONDecodeError:
                    # 【修改点B】如果内嵌JSON解析失败，也触发回退
                    print(f"--- [Agent WARNING]: Failed to decode inner JSON from content. ---")
                    return jsonify(_generate_fallback_response(tools_schema))
            else:
                tool_calls_list = message.get('tool_calls')

            if not tool_calls_list:
                print(f"--- [Agent ERROR]: Could not find 'tool_calls' in the response. Full message: {message} ---")
                return jsonify(_generate_fallback_response(tools_schema)) # 也可以使用回退

            tool_call = tool_calls_list[0]
            tool_name = tool_call.get('function', {}).get('name')
            
            if not tool_name:
                # 在服务器端记录详细的错误日志，用于调试
                print(f"--- [Agent WARNING]: Model returned a tool call with a missing function name. Full tool_call: {tool_call} ---")
                # 向用户返回统一的、友好的回退响应
                return jsonify(_generate_fallback_response(tools_schema))

            print(f"--- [Agent]: Model decided to call tool: '{tool_name}' ---")

            if tool_name in AVAILABLE_TOOLS:
                try:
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

                    split_parts = polished_text.split('你可以问我：')
                    core_text = split_parts[0].strip()  # 核心说明文本（去空白）
                    question_part = split_parts[1]  # 问题列表部分

                    # 步骤2：提取三个问题
                    extracted_questions = []
                    for line in question_part.split('\n'):
                        line_trimmed = line.strip()
                        if line_trimmed.startswith('- '):  # 筛选问题行
                            extracted_questions.append(line_trimmed.replace('- ', ''))

                    if len(extracted_questions)==0:
                        return jsonify(
                            {"response": polished_text, "type": "polished_text"})
                    else:
                        return jsonify(
                            {"response": core_text, "suggestion": extracted_questions, "type": "polished_text"})

                # 【修改点B】模型提供的参数是无效的JSON
                except json.JSONDecodeError as e:
                    print(f"--- [Agent WARNING]: Model provided invalid JSON for tool '{tool_name}': {e} ---")
                    return jsonify(_generate_fallback_response(tools_schema))

                # 【修改点C】工具执行过程中失败
                except Exception as tool_exc:
                    print(f"--- [Agent ERROR]: Tool '{tool_name}' execution failed: {tool_exc} ---")
                    return jsonify(_generate_fallback_response(tools_schema))
            
            # 【修改点A】模型尝试调用未知的工具
            else:
                print(f"--- [Agent WARNING]: Model tried to call unknown tool: '{tool_name}' ---")
                return jsonify(_generate_fallback_response(tools_schema))
        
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
            
            # system_prompt = f"你是一名专业的健康顾问。请根据以下用户的已知健康数据摘要，来回答用户的问题。摘要：{context_summary}"

            system_prompt = f"""
            你是一名专业的健康顾问。请根据以下用户的已知健康数据摘要，来回答用户的问题。【摘要】{context_summary}

            请按以下要求处理：
            1. 回答用户提出的问题：
               - 针对用户提出的问题回答内容尽可能多一些
            2. 回答用户问题后，基于上述摘要生成3个健康相关问题，需严格满足：
               - 紧扣摘要具体数据，不编造信息；
               - 每个问题长度6~8个字，简洁明确；
               - 方向可覆盖指标解读、健康建议、复查提示等。

            【输出格式要求】
            严格按以下结构输出，不添加任何额外文字：
            用户问题回答：[针对用户问题的具体回复]
            问题1：[6~8个字的问题]
            问题2：[6~8个字的问题]
            问题3：[6~8个字的问题]
            """
            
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

            answer = direct_answer.split("用户问题回答：")[1].split("问题1：")[0].strip()

            # 提取3个问题
            questions = []
            for line in direct_answer.strip().split("\n"):
                if line.startswith("问题"):
                    question = line.split("：", 1)[1].strip()
                    questions.append(question)


            return jsonify({"response": answer,"suggestion":questions, "type": "text"})

    except Exception as e:
        print(f"Agent-GLM交互出错: {e}")
        return jsonify({"error": f"与AI代理交互时出错: {e}"}), 500