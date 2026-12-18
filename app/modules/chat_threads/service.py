from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID

from app.modules.chat_threads.exceptions import ChatThreadNotFound
from app.modules.chat_threads.models import ChatThread
from app.modules.chat_threads.repository import ChatThreadRepository
from app.modules.chat_threads.schemas import ChatMessageResponse, ChatHistoryResponse

class ChatThreadService:
    """客服对话服务类"""
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def add(self, user_id: int, title: str) -> ChatThread:
        """添加新的客服对话"""

        # 用上下文管理器，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象映射到数据库 一条数据
            chat_thread = ChatThread(user_id=user_id, title=title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)
            return chat_thread

    async def list_by_user(self, user_id: int):
        return await self.repository.list_by_user_id(user_id)

    async def rename(self, user_id: int, id: str, title: str):
        async with self.session.begin():
            # 1. 检查当前用户是否是客服对话的所有者
            chat_thread = await self.repository.required_owner(user_id, id)
            if not chat_thread:
                raise ChatThreadNotFound
            # 2. 修改标题
            chat_thread.title = title
            # 3. 刷新数据
            await self.session.flush()
            await self.session.refresh(chat_thread)
            return chat_thread

    async def delete(self, thread_id: UUID, user_id: int) -> None:
        """删除会话和历史消息（state的所有快照）"""
        async with self.session.begin():
            thread = await self.repository.required_owner(user_id=user_id, id=thread_id)
            if not thread:
                raise ChatThreadNotFound
            # 删除历史消息
            await self.agent.checkpointer.adelete_thread(thread_id)
            # 删除会话
            await self.repository.delete(thread=thread)

    async def get_chat_history(self, user_id: int, thread_id: UUID):
        # 校验当前会话是否属于当前用户
        thread = await self.repository.required_owner(user_id=user_id, id=thread_id)
        if not thread:
            raise ChatThreadNotFound
        # 查询会话历史
        config = {"configurable": {"thread_id": thread_id}}
        state_snapshot = await self.agent.aget_state(config)
        additional_info = state_snapshot.values.get("additional_infos", {})


        # 封装历史消息
        messages = []
        for message in state_snapshot.values.get("messages", []):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue

            if message.content:
                msg_additional_info = additional_info.get(message.id) if role == "assistant" else None
                print(f"msg_additional_info的内容是：{msg_additional_info}")
                messages.append(ChatMessageResponse(role=role,
                                                    content=message.text,
                                                    additional_info=msg_additional_info or {}))


        # 处理interrupt
        interrupts = None
        if hasattr(state_snapshot, "interrupts") and state_snapshot.interrupts:
            interrupts = state_snapshot.interrupts
        elif hasattr(state_snapshot, "tasks") and state_snapshot.tasks:
            for task in state_snapshot.tasks:
                if hasattr(task, "interrupts") and task.interrupts:
                    interrupts = task.interrupts
                    break



        return ChatHistoryResponse(
            thread_id=thread_id,
            messages=messages,
            interrupt=interrupts[0].value if interrupts else None)


