import json
from app.state import get_session, set_session
from app.services.zhipuai_client import get_glm_response
from app.toolkit.knowledge import get_knowledge_for_prompt
from app.config import ZHIPU_API_TOKEN, GLM_API_URL, GLM_MODEL_NAME
# (这里粘贴之前在 app.py 中定义的所有 tool_* 函数)
# 例如 tool_get_specific_metric, tool_reset_session 等
# 注意：原先的 tool_get_full_analysis_report 为方便演示，这里也只返回模拟内容
from app.toolkit.knowledge import get_knowledge_for_prompt, get_flat_knowledge_base
import httpx
import os
import uuid
import sys
def del_session(session_id):
    """從 Redis 刪除一個會話。"""
    redis_client.delete(session_id)

def tool_get_full_analysis_report(session_id: str) -> str:
    """
    工具函数：获取并生成完整的健康分析报告。
    它从会话中读取数据，然后调用GLM模型生成报告。
    """
    print(f"--- [Tool Executing] tool_get_full_analysis_report for session: {session_id} ---")
    
    # 从会话中获取数据
    session_data = get_session(session_id)
    if not session_data or 'full_analysis' not in session_data:
        return "工具执行失败：未找到有效的分析数据。请先上传文件进行分析。"

    full_api_data = session_data['full_analysis']
    
    # 检查API Token
    if not ZHIPU_API_TOKEN:
        return "报告生成失败：服务器未配置ZHIPU_API_TOKEN。"

    # --- 调用LLM生成报告的核心逻辑 ---
    prompt = "你是一名专业的心脏健康数据分析师HeartTalk。请根据以下提供的心电图（ECG）详细分析数据，为用户生成一份专业、简洁且通俗易懂的健康总结报告。报告应分点阐述，并给出一个总体的健康建议。请使用Markdown格式化你的回答。\n\n--- 分析数据摘要 ---\n"
    
    for key, value in full_api_data.items():
        if isinstance(value, dict):
            prompt += f"\n**{key}**:\n"
            for sub_key, sub_value in value.items():
                prompt += f"- {sub_key}: {sub_value}\n"
    prompt += "\n请基于以上完整数据开始生成报告："

    try:

        report_data = get_glm_response(messages=[{"role": "user", "content": prompt}])
        
        content = report_data['choices'][0]['message']['content']
        cleaned_content = content.replace("<think>", "").replace("</think>", "").strip()
        print("--- [Tool Finished] Report generated successfully. ---")
        return cleaned_content

    except Exception as e:
        print(f"调用GLM生成报告时出错: {e}")
        return f"调用AI生成报告时出错: {e}"


def tool_reset_session(session_id: str) -> str:
    if get_session(session_id): # 先檢查 session 是否存在
        del_session(session_id) # 再從 Redis 刪除
        print(f"--- Session {session_id} has been reset. ---")
        return "会话已成功重置。您可以上传新文件开始新的分析了。"
    return "操作失败：未找到需要重置的会话。"

def tool_get_specific_metric(session_id: str, metric_name: str) -> str:
    """
    简单查询工具：接收一个标准化的指标名称，查询并返回其值。
    """
    print(f"--- [Simple Tool Executing] for session: {session_id} with precise metric: '{metric_name}' ---")
    
    session_data = get_session(session_id)
    if not session_data or 'full_analysis' not in session_data:
        return f"查询失败（{metric_name}）：未找到分析数据。"
    
    full_data = session_data['full_analysis']
    flat_kb = get_flat_knowledge_base() # 从 knowledge.py 导入
    
    key_to_find = metric_name.upper()
    
    # 在所有可能的子字典中查找
    value = full_data.get('Features', {}).get(key_to_find) or \
            full_data.get('HRVIndex', {}).get(key_to_find) or \
            full_data.get('HealthIndex', {}).get(key_to_find)

    if value is not None:
        metric_info = flat_kb.get(key_to_find, {})
        name_cn = metric_info.get("name_cn", key_to_find)
        return f"- {name_cn} ({key_to_find}): **{value}**"
    else:
        return f"- 未能在您的数据中找到指标 {key_to_find} 的值。"

# --- 这是全新的 run_mcp_analysis_tool 函数 ---
def run_mcp_analysis_tool(session_id: str, method: str, filter_type: str = 'BandPass') -> str:
    """
    代理工具函數：透過HTTP請求呼叫在背景執行的MCP伺服器（最終正確版本）。
    """
    print(f"\n--- [HTTP Tool Calling] for session: {session_id} with method: '{method}' ---")
    
    session = get_session(session_id)
    ecg_data = session.get('ecg_signal')
    if not ecg_data:
        return "錯誤：會話中缺少ECG訊號資料，無法進行分析。"

    tool_name_map = {
        "HeartAge": "predict_heart_age_from_file",
        "LVEF": "estimate_lvef_from_file",
        "FeatureDB": "extract_ecg_features_from_file",
        "Reverse": "check_device_orientation_from_file",
        "SignalQuality": "check_signal_quality_from_file",
        "RespiratoryRate": "calculate_respiratory_rate_from_file",
        "BeatAF": "analyze_atrial_fibrillation_from_file",
        "ECGFM": "analyze_ecg_classification_from_file",
        "BloodK": "estimate_blood_potassium_from_file",
        "CAG": "estimate_cad_risk_from_file",
        "GLS": "estimate_gls_from_file",
        "RVEF": "estimate_rvef_from_file",
        "BeatNSV": "classify_beats_nsv_from_file",
        "SleepStage": "analyze_sleep_stage_from_file",
        "QrsDetect-0": "detect_qrs_complex_from_file",
        "STTC": "analyze_st_t_change_from_file",
    }
    
    real_tool_name = tool_name_map.get(method)
    if not real_tool_name:
        return f"錯誤：未知的分析方法 '{method}'"
    arguments = {

        "ecg_data": ecg_data
    }
    if method not in ['HeartAge', 'RespiratoryRate']:
        arguments['filter_type'] = filter_type
    # 【核心修改】建構完全正確的酬載
        mcp_request_payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": real_tool_name,
                "arguments": {
                    "ecg_data": ecg_data, # <--- 將 ecg_data 放在這裡"New York"
                    "filter_type": filter_type, # <--- 將 filter_type 放在這裡
                            }, # <--- 將包含所有參數的 kwargs 物件賦值到這裡
            },
            "id": str(uuid.uuid4()),
        }
    else:  
                mcp_request_payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": real_tool_name,
                "arguments": {
                    "ecg_data": ecg_data, # <--- 將 ecg_data 放在這裡"New York"
                            }, # <--- 將包含所有參數的 kwargs 物件賦值到這裡
            },
            "id": str(uuid.uuid4()),
        }
    mcp_server_url = "http://82.156.205.186:8123/mcp"
    
    try:
        print(f"--- [HTTP Tool Calling] Sending request to {mcp_server_url} ---")
        with httpx.Client(timeout=60.0) as client:
            headers = { "Content-Type": "application/json", "Accept": "application/json, text/event-stream" }
            response = client.post(mcp_server_url, json=mcp_request_payload, headers=headers)
            response.raise_for_status()
            
            response_text = response.text
            
            if not response_text:
                return "MCP伺-服器執行成功，但未返回任何具體內容。"

            if "data: " in response_text:
                json_part = response_text.split("data: ", 1)[1]
            else:
                json_part = response_text

            try:
                response_data = json.loads(json_part)
            except json.JSONDecodeError:
                return f"MCP伺服器回應解析失敗：收到了非JSON格式的回應 '{json_part}'"

            if response_data.get("result", {}).get("isError"):
                error_text = response_data["result"]["content"][0]["text"]
                return f"MCP工具執行失敗：{error_text}"

            result_text = response_data.get("result", {}).get("content", [{}])[0].get("text", "未能從MCP伺服器獲取有效結果。")
            
            print(f"--- [HTTP Tool Calling] Received result: {result_text} ---")
            return result_text
    except httpx.RequestError as e:
        return f"呼叫MCP伺服器時發生網路錯誤: {e}"
    except Exception as e:
        return f"呼叫MCP分析工具時發生未知錯誤: {e}"
# ... 如果有更多tool函数，都放在这里

# 工具箱的注册表
AVAILABLE_TOOLS = {
    "tool_get_full_analysis_report": tool_get_full_analysis_report,
    "tool_reset_session": tool_reset_session,
    "tool_get_specific_metric": tool_get_specific_metric,
    'tool_run_specific_analysis': run_mcp_analysis_tool,
    # ... 如果有更多tool函数，都放在这里
}
