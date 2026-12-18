from app.core.exceptions import ApplicationError


class ChatThreadNotFound(ApplicationError):
    """客服对话不存在 或 不属于当前用户"""
    status_code: int = 400  # 默认HTTP状态码
    code: str = "CHAT_THREAD_NOT-FOUND"  # 默认错误码
    message: str = "客服对话不存在 或 不属于当前用户"  # 默认错误信息
