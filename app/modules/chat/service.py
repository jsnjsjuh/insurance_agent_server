import json
from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from langchain_core.messages import AIMessage
from langgraph.types import Command
from app.agents.schemas import InsuranceAgentContext
from app.modules.chat.schema import ChatRequest
from app.modules.chat_threads.exceptions import ChatThreadNotFound
from app.modules.chat_threads.repository import ChatThreadRepository




class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.agent = agent
        self.repository = ChatThreadRepository(session)

    async def chat_stream(self, user_id: int, request: ChatRequest):
        """实现agent流式对话的函数"""

        # 校验，判断当前thread_是否属于当前用户
        chat_thread = await self.repository.required_owner(user_id, request.thread_id)
        if not chat_thread:
            raise ChatThreadNotFound


        # 组织消息
        if request.decision:
            _input = Command(resume=request.decision)
        else:
            _input = {"messages": [HumanMessage(request.message)]}
        # 组织config，实现会话记忆
        config = {"configurable": {"thread_id": request.thread_id}}
        #
        context = InsuranceAgentContext(user_id=user_id)
        stream = self.agent.astream_events(
            input=_input,
            config=config,
            context=context,
            version="v2",

        )
        final_message_id: str | None = None
        additional_info: dict = {}
        last_custom_sent: str | None = None

        # 调用agent 返回结果

        has_sent_message = False

        # 2. 逐条遍历事件
        async for event in stream:

            event_type = event.get("event")

            # 情况一：大模型流式输出
            if event_type == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and getattr(chunk, "content", None):
                    if  getattr(chunk, "id", None):
                        final_message_id = chunk.id
                    text = chunk.content
                    if isinstance(text, str) and text:
                        has_sent_message = True
                        yield ServerSentEvent(data=text, event="message")

            # 情况二：非流式固定回复
            elif event_type == "on_chain_end":
                # 【关键日志】如果你在终端看到这条日志一直刷，但没有 yield 出内容，说明结构不对
                print(f"🔥 [Debug] 触发 on_chain_end, 节点名: {event.get('name')}")

                if not has_sent_message:
                    try:
                        output = event.get("data", {}).get("output", {})

                        # 看看 output 到底是什么结构
                        print(f"🔥 [Debug] output 类型: {type(output)}, 内容: {output}")

                        last_content = None

                        # 情况A: output 是一个字典，里面包含 messages 列表
                        if isinstance(output, dict) and "messages" in output:
                            messages = output["messages"]
                            if messages:
                                last_msg = messages[-1]
                                last_content = getattr(last_msg, "content", str(last_msg))
                                if getattr(last_msg, "id", None):
                                    final_message_id = last_msg.id

                        # 情况B: output 本身就是一个 AIMessage 或字符串
                        elif hasattr(output, "content"):
                            last_content = output.content
                            if getattr(output, "id", None):
                                final_message_id = output.id
                        elif isinstance(output, str):
                            last_content = output

                        # 如果提取到了内容，发送给前端
                        if last_content and isinstance(last_content, str):
                            has_sent_message = True
                            yield ServerSentEvent(data=last_content, event="message")

                    except Exception as e:
                        print(f"❌ [Debug] 提取 on_chain_end 内容失败: {e}")

            # 处理dispatch_custom_event
            if event_type == "on_custom_event":
                if event.get("name") == "additional_info":
                    custom_data = event.get("data", {})
                    print(f"捕获到自定义数据：{custom_data}")
                    if custom_data:
                        sources_data = custom_data.get("data", custom_data)
                        additional_info = sources_data
                        print(f"捕获到自定义数据：{sources_data}")
                    yield ServerSentEvent(data=sources_data, event="additional_info")




            # 情况四，处理确认保存的中断并发送给前端
            data = event.get("data", {})
            if isinstance(data, dict) and "chunk" in data and isinstance(data["chunk"], dict) and "__interrupt__" in data["chunk"]:
                for interrupt_item in data["chunk"]["__interrupt__"]:
                    yield ServerSentEvent(data=interrupt_item.value, event="interrupt")
                break


        # 处理刷新后应用条款消失问题
        # 流结束，用最新的state_snapshot获取可靠的message_id
        if additional_info:
            snapshot = await self.agent.aget_state(config)
            messages = snapshot.values.get("messages", [])
            last_ai_message_id = None
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and getattr(msg, "id", None):
                    last_ai_message_id = msg.id
                    break
            if last_ai_message_id:
                await self.agent.aupdate_state(
                    config, {"additional_infos": {str(last_ai_message_id): additional_info}}
                )
                print(f"已写回additional_infos，key：{last_ai_message_id}")


        # 3. 无论如何，保证最后一定发出 done 事件，关闭前端 loading
        print("🔥 [Debug] 发送 [DONE] 结束标志")
        yield ServerSentEvent(data="[DONE]", event="done")
