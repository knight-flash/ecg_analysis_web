import redis
import json # 我們需要 json 來序列化和反序列化 Python 字典

# 建立一個 Redis 客戶端連接
# decode_responses=True 是一個重要的設定，它會自動將 Redis 回傳的 bytes 解碼為 utf-8 字串
redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

def set_session(session_id, data, expiration_seconds=7200):
    """
    將會話資料序列化為 JSON 字串並存入 Redis，設定一小時過期時間。
    """
    # Python 字典 -> JSON 字串
    value = json.dumps(data)
    redis_client.set(session_id, value, ex=expiration_seconds)

def get_session(session_id):
    """
    從 Redis 讀取會話資料並反序列化為 Python 字典。
    """
    value = redis_client.get(session_id)
    if value:
        # JSON 字串 -> Python 字典
        return json.loads(value)
    return None

def update_session_status(session_id, new_status, report_content=None):
    """
    一個專門用來更新會話狀態和報告的輔助函式。
    """
    session_data = get_session(session_id)
    if session_data:
        session_data['status'] = new_status
        if report_content:
            session_data['report'] = report_content
        set_session(session_id, session_data)
    return session_data