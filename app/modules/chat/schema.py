from typing import Any
from uuid import UUID
from pydantic import Field
from app.common.schemas import BaseSchema

class ChatRequest(BaseSchema):
    """基础对话请求"""
    thread_id: UUID
    message: str | None = Field(min_length=1, default=None)
    decision: dict[str, Any] | None = None