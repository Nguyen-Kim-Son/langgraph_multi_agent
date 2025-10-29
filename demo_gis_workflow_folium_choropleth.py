import os, json, random
import pandas as pd
import folium
from folium.plugins import Fullscreen
import branca.colormap as cm
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Optional, Dict, Any

# ----- Config -----
LOCAL_PROVINCE_JSON = "province.json"   # file bạn vừa upload
VN_COORDS = {
    "Hà Nội": (21.0285, 105.8542),
    "Hồ Chí Minh": (10.8231, 106.6297),
    "Đà Nẵng": (16.0544, 108.2022),
    "Hải Phòng": (20.8449, 106.6881),
    "Cần Thơ": (10.0452, 105.7469),
    "Huế": (16.4637, 107.5909),
    "An Giang": (10.5216, 105.1259),
    "Bắc Ninh": (21.1861, 106.0763),
    "Cà Mau": (9.1769, 105.1524),
    "Cao Bằng": (22.6650, 106.2570),
    "Đắk Lắk": (12.7100, 108.2370),
    "Điện Biên": (21.3860, 103.0160),
    "Đồng Nai": (10.9460, 106.8243),
    "Đồng Tháp": (10.4930, 105.6880),
    "Gia Lai": (13.9833, 108.0000),
    "Hà Tĩnh": (18.3559, 105.8875),
    "Hưng Yên": (20.8526, 106.0173),
    "Khánh Hòa": (12.2584, 109.0526),
    "Lai Châu": (22.3687, 103.3119),
    "Lâm Đồng": (11.9404, 108.4583),
    "Lạng Sơn": (21.8537, 106.7615),
    "Lào Cai": (22.3381, 104.1486),
    "Nghệ An": (19.2342, 104.9200),
    "Ninh Bình": (20.2506, 105.9740),
    "Phú Thọ": (21.3227, 105.1060),
    "Quảng Ngãi": (15.1205, 108.7923),
    "Quảng Ninh": (21.0064, 107.2925),
    "Quảng Trị": (16.7537, 107.1890),
    "Sơn La": (21.3270, 103.9100),
    "Tây Ninh": (11.3100, 106.0980),
    "Thái Nguyên": (21.5930, 105.8440),
    "Thanh Hóa": (19.8067, 105.7760),
    "Tuyên Quang": (21.8230, 105.2180),
    "Vĩnh Long": (10.2500, 105.9570),
}

# ----- State -----
class GISState(TypedDict, total=False):
    messages: list
    df: Optional[pd.DataFrame]
    artifacts: Dict[str, Any]
    _map_obj: Optional[folium.Map]

# ----- Nodes -----
def data_ingest(state: GISState):
    with open(LOCAL_PROVINCE_JSON, "r", encoding="utf-8") as f:
        blob = json.load(f)
    provinces = [v["name"] for v in blob.values()]
    df = pd.DataFrame({"province": provinces})
    # thêm tọa độ
    df["lat"] = df["province"].map(lambda p: VN_COORDS.get(p, (None,None))[0])
    df["lon"] = df["province"].map(lambda p: VN_COORDS.get(p, (None,None))[1])
    return Command(goto="spatial_analyzer", update={"df": df})

def spatial_analyzer(state: GISState):
    df = state["df"].copy()
    rng = random.Random(42)
    df["rainfall_mm"]   = [rng.randint(100,500) for _ in range(len(df))]
    df["elevation_m"]   = [rng.randint(1,200)   for _ in range(len(df))]
    df["river_density"] = [rng.uniform(0.2,1.2) for _ in range(len(df))]
    norm = lambda s: (s - s.min())/(s.max() - s.min() + 1e-9)
    df["flood_risk"] = (0.5*norm(df["rainfall_mm"]) +
                        0.4*norm(df["river_density"]) +
                        0.1*(1 - norm(df["elevation_m"]))).clip(0,1).round(3)
    return Command(goto="viz_markers", update={"df": df})

def viz_markers(state: GISState):
    df = state["df"]
    m = folium.Map(location=(16.0,107.5), zoom_start=5.5, tiles="CartoDB positron")
    Fullscreen().add_to(m)
    cmap = cm.linear.YlOrRd_09.scale(0,1); cmap.caption = "Flood risk (0–1)"; cmap.add_to(m)
    for _, r in df.iterrows():
        if pd.notna(r["lat"]) and pd.notna(r["lon"]):
            risk = float(r["flood_risk"])
            folium.CircleMarker((r["lat"], r["lon"]),
                                radius=6+10*risk, color=cmap(risk),
                                fill=True, fill_color=cmap(risk), fill_opacity=0.85,
                                popup=f"{r['province']}: {risk:.3f}").add_to(m)
    out = "gis_workflow_markers.html"; m.save(out)
    return Command(goto=END, update={"_map_obj": m, "artifacts": {"map_html": out}})

# ----- Build & Run -----
def main():
    g = StateGraph(GISState)
    g.add_node("data_ingest", data_ingest)
    g.add_node("spatial_analyzer", spatial_analyzer)
    g.add_node("viz_markers", viz_markers)
    g.add_edge(START, "data_ingest")
    graph = g.compile()

    result = graph.invoke({})
    print("Map saved:", result["artifacts"]["map_html"])
    try:
        from IPython.display import display
        display(result["_map_obj"])
    except:
        pass

if __name__ == "__main__":
    main()
