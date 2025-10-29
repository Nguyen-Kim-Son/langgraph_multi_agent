import os
import random
import pandas as pd
import folium
from folium.plugins import Fullscreen
import branca.colormap as cm
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langchain_core.messages import HumanMessage, AIMessage

# ---------------- State ----------------
class GISState(TypedDict, total=False):
    messages: list
    df: Optional[pd.DataFrame]
    map_path: Optional[str]
    _map_obj: Optional[folium.Map]  # giữ map để render inline

# Tọa độ xấp xỉ một số tỉnh/thành VN
VN_COORDS = {
    "Hà Nội": (21.0285, 105.8542),
    "Hải Phòng": (20.8449, 106.6881),
    "Đà Nẵng": (16.0544, 108.2022),
    "Huế": (16.4637, 107.5909),
    "Quảng Nam": (15.5394, 108.0191),
    "Quảng Ngãi": (15.1205, 108.7923),
    "Khánh Hòa": (12.2584, 109.0526),
    "Cần Thơ": (10.0452, 105.7469),
    "TP.HCM": (10.8231, 106.6297),
}

# ---------------- Nodes ----------------
def data_ingest(state: GISState):
    provinces = list(VN_COORDS.keys())
    rng = random.Random(42)
    rows = []
    for p in provinces:
        rows.append({
            "province": p,
            "lat": VN_COORDS[p][0],
            "lon": VN_COORDS[p][1],
            "rainfall_mm": rng.randint(100, 500),
            "elevation_m": rng.randint(1, 200),
            "river_density": rng.uniform(0.2, 1.2),
        })
    df = pd.DataFrame(rows)
    msg = AIMessage(content=f"[data_ingest] loaded {len(df)} rows with synthetic features.")
    return Command(goto="spatial_analyzer", update={"df": df, "messages": state.get("messages", []) + [msg]})

def spatial_analyzer(state: GISState):
    df = state.get("df")
    if df is None:
        raise RuntimeError("No dataframe in state")
    norm = lambda s: (s - s.min()) / (s.max() - s.min() + 1e-9)
    risk = 0.5*norm(df["rainfall_mm"]) + 0.4*norm(df["river_density"]) + 0.1*(1 - norm(df["elevation_m"]))
    df = df.assign(flood_risk=risk.clip(0,1).round(3))
    top3 = df.sort_values("flood_risk", ascending=False).head(3)[["province","flood_risk"]].to_dict(orient="records")
    msg = AIMessage(content=f"[spatial_analyzer] computed flood_risk; top3={top3}")
    return Command(goto="viz_designer", update={"df": df, "messages": state.get("messages", []) + [msg]})

def viz_designer(state: GISState):
    df = state.get("df")
    if df is None:
        raise RuntimeError("No dataframe to visualize")

    center = (16.0, 107.5)
    m = folium.Map(location=center, zoom_start=5.5, tiles="CartoDB positron")
    Fullscreen().add_to(m)

    # Color scale
    colormap = cm.linear.YlOrRd_09.scale(0, 1).to_step(10)
    colormap.caption = "Flood risk (0–1)"
    colormap.add_to(m)

    # Circle markers
    for _, r in df.iterrows():
        risk = float(r["flood_risk"])
        folium.CircleMarker(
            location=(float(r["lat"]), float(r["lon"])),
            radius=6 + 10*risk,
            color=colormap(risk),
            fill=True, fill_color=colormap(risk), fill_opacity=0.85,
            popup=folium.Popup(
                f"<b>{r['province']}</b><br>"
                f"rainfall: {r['rainfall_mm']} mm<br>"
                f"elevation: {r['elevation_m']} m<br>"
                f"river density: {r['river_density']:.2f} km/km²<br>"
                f"<b>flood_risk:</b> {risk:.3f}", max_width=260
            )
        ).add_to(m)

    out = os.path.abspath("gis_workflow_map.html")
    m.save(out)
    msg = AIMessage(content=f"[viz_designer] saved interactive map to {out}")
    # Lưu map object trong state để có thể render inline
    return Command(goto=END, update={"map_path": out, "_map_obj": m, "messages": state.get("messages", []) + [msg]})

# ---------------- Build & run ----------------
def main():
    g = StateGraph(GISState)
    g.add_node("data_ingest", data_ingest)
    g.add_node("spatial_analyzer", spatial_analyzer)
    g.add_node("viz_designer", viz_designer)
    g.add_edge(START, "data_ingest")
    graph = g.compile()

    result = graph.invoke({"messages": [HumanMessage(content="Run GIS workflow (folium)")]} )
    for m in result["messages"]:
        role = getattr(m, "name", None) or getattr(m, "type", "msg")
        print(f"- {role}: {getattr(m, 'content', m)}")
    print("Map saved:", result.get("map_path"))

    # ---- Auto-render inline nếu đang ở Jupyter/Colab ----
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None and result.get("_map_obj") is not None:
            from IPython.display import display
            print("Rendering inline map preview...")
            display(result["_map_obj"])
    except Exception as e:
        # Không chặn chương trình nếu không render được
        print("Inline render skipped:", e)

if __name__ == "__main__":
    main()
