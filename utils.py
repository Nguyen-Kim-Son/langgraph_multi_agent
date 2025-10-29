
import os, re
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import Command

def get_model(use_dummy=False):
    return None if use_dummy else ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

def decide_next_agent_via_llm(model, message_text: str, candidates: List[str]):
    if model is None:
        # simple fallback
        text = message_text.lower()
        if "analy" in text:
            return "analyst", "Routing to analyst (heuristic)."
        return "__end__", "Nothing else to do. Finishing."
    system = (
    "You are a router. Choose the best next node to call given the user message. "
    f"Valid options: {candidates + ['__end__']}. "
    "Respond ONLY in JSON: {{\"next_agent\": \"<one-of-options>\", \"content\": \"<assistant reply>\"}}."
    )
    resp = model.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": message_text}
    ])
    text = resp.content if hasattr(resp, "content") else str(resp)
    m = re.search(r'\{\s*"next_agent"\s*:\s*"([^"]+)"\s*,\s*"content"\s*:\s*"([^"]*)"\s*\}', text, re.S)
    if not m:
        return "__end__", text.strip()
    return m.group(1), m.group(2)
