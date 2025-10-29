
from typing import Annotated
from langgraph.prebuilt import InjectedState, create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

def _get_parent_state(state: Annotated[dict, InjectedState]):
    return dict(state) if isinstance(state, dict) else {}

def agent_research(state: Annotated[dict, InjectedState]):
    parent = _get_parent_state(state)
    last_user = None
    for m in reversed(parent.get("messages", [])):
        if getattr(m, "type", "") == "human" or getattr(m, "role", "") == "user":
            last_user = m.content
            break
    return f"[research tool] Drafted a plan and candidate sources for: {last_user or '<no input>'}"

def agent_analyze(state: Annotated[dict, InjectedState]):
    return "[analyze tool] Computed metrics, summarized findings, and produced bullet points."

def main():
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    tools = [agent_research, agent_analyze]
    supervisor = create_react_agent(model, tools)
    result = supervisor.invoke({"messages": [HumanMessage(content="Tạo kế hoạch & sau đó phân tích dữ liệu mưa lũ theo tỉnh.")]})
    print(result)

if __name__ == "__main__":
    main()
