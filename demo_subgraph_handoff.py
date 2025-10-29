
from typing import Literal
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command
from langchain_core.messages import HumanMessage, AIMessage

def alice_inner(state: MessagesState):
    return Command(
        goto="bob",
        update={"messages": [AIMessage(content="[alice] handing off to bob", name="alice")]},
        graph=Command.PARENT
    )

def make_alice():
    g = StateGraph(MessagesState)
    g.add_node("alice_inner", alice_inner)
    g.add_edge(START, "alice_inner")
    return g.compile()

def bob_node(state: MessagesState):
    return Command(
        goto=END,
        update={"messages": [AIMessage(content="[bob] received control, summarizing... Done.", name="bob")]}
    )

def main():
    alice_graph = make_alice()
    parent = StateGraph(MessagesState)

    def call_alice(state: MessagesState) -> Command[Literal["bob"]]:
        return alice_graph.invoke(state)

    parent.add_node("alice", call_alice)
    parent.add_node("bob", bob_node)
    parent.add_edge(START, "alice")
    graph = parent.compile()

    out = graph.invoke({"messages": [HumanMessage(content="Start the workflow")]})
    for m in out["messages"]:
        role = getattr(m, "name", None) or getattr(m, "type", "msg")
        print(f"- {role}: {getattr(m, 'content', m)}")

if __name__ == "__main__":
    main()
