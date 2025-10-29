
# LangGraph Multi‑Agent Handoffs – Scripts

Quick start on Colab or local:

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...  # or set in your shell profile
python demo_network.py
python demo_supervisor_tools.py
python demo_subgraph_handoff.py
```

These scripts mirror the official LangGraph multi-agent **handoffs** docs:
- Explicit `Command(goto=..., update=...)` handoffs
- Supervisor (tool‑calling) using `create_react_agent` with tools and `InjectedState`
- Subgraph → parent handoff using `Command(graph=Command.PARENT)`
