
import os
from typing import Literal
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command
from langchain_core.messages import HumanMessage, AIMessage
from utils import get_model, decide_next_agent_via_llm

def researcher(state: MessagesState) -> Command[Literal["analyst", END]]:
    last_user = None
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "human" or getattr(m, "role", "") == "user":
            last_user = m.content
            break
    if last_user is None:
        last_user = "No user message provided."
    next_agent, assistant_content = decide_next_agent_via_llm(get_model(), last_user, ["analyst"])
    content = f"[researcher]\n{assistant_content}\n\nPlan: outline key steps and sources."
    return Command(goto=next_agent, update={"messages": [AIMessage(content=content, name="researcher")]})

def analyst(state: MessagesState) -> Command[Literal[END, "analyst"]]:
    content = "[analyst]\nBased on the plan/notes, here is a concise analysis and conclusions."
    return Command(goto=END, update={"messages": [AIMessage(content=content, name="analyst")]})

def main():
    builder = StateGraph(MessagesState)
    builder.add_node("researcher", researcher)
    builder.add_node("analyst", analyst)
    builder.add_edge(START, "researcher")
    graph = builder.compile()

    out = graph.invoke({"messages": [HumanMessage(content="Hãy tìm tài liệu flood prediction ở Việt Nam và đề xuất cách đánh giá.")]})
    for m in out["messages"]:
        role = getattr(m, "name", None) or getattr(m, "type", "msg")
        print(f"- {role}: {getattr(m, 'content', m)}")

if __name__ == "__main__":
    main()
