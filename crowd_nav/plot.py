import json
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Polygon
import os

# Silverstone width (mét)
TRACK_WIDTH = 35


def load_track():
    geojson_file = os.path.join(
        os.path.dirname(__file__),
        "gb-1948.geojson")
    with open(geojson_file, "r") as f:
        data = json.load(f)

    coords = np.array(
        data["features"][0]["geometry"]["coordinates"],
        dtype=float
    )

    lon = coords[:, 0]
    lat = coords[:, 1]

    # Đổi sang MÉT: Lấy điểm đầu tiên làm gốc (0,0)
    lon0 = lon[0]
    lat0 = lat[0]

    meters_per_degree_lat = 111132.0
    meters_per_degree_lon = 111132.0 * np.cos(np.radians(lat0))

    x = (lon - lon0) * meters_per_degree_lon
    y = (lat - lat0) * meters_per_degree_lat

    # Trả về dạng danh sách (list) thuần để tương thích với file code base
    return np.column_stack((x, y)).tolist()


def generate_track_boundaries(centerline, width=TRACK_WIDTH):
    line = LineString(centerline)
    
    # Tạo vùng buffer xung quanh tim đường bằng một nửa chiều rộng đường đua
    # join_style=1 giúp các khúc cua mượt hơn
    track_ribbon = line.buffer(width / 2.0, join_style=1)
    
    outer_coords = np.array(track_ribbon.exterior.coords)
    
    if len(track_ribbon.interiors) > 0:
        inner_coords = np.array(track_ribbon.interiors[0].coords)
    else:
        inner_coords = centerline 
        print("Warning: Track width is too large; inner boundary collapsed.")

    return inner_coords, outer_coords


def plot_track(ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 10))
    
    # ĐÃ SỬA: Ép kiểu ngược lại về Numpy Array để thực hiện các phép vẽ hình hình học bên dưới
    centerline = np.array(load_track())
    
    inner, outer = generate_track_boundaries(centerline, width=TRACK_WIDTH)

    # 1. Tô màu xám đậm cho mặt đường đua (asphalt) bằng phương pháp Path Patch của Maplotlib
    # Điều này tránh việc fill đè màu nền đen lên các object khác
    track_asphalt = Polygon(outer, [inner])
    x_out, y_out = track_asphalt.exterior.xy
    ax.fill(x_out, y_out, color="#333333", zorder=1, label="Track Surface")
    
    for interior in track_asphalt.interiors:
        x_in, y_in = interior.xy
        # Trả vùng infield về màu nền chung (ở đây chọn mặc định là màu trắng/transparent)
        ax.fill(x_in, y_in, color="#FFFFFF", zorder=2)

    # 2. Vẽ đường biên dạng Mét thực tế
    ax.plot(inner[:, 0], inner[:, 1], color="#FBFF00", linewidth=2, zorder=3, label="Inner Boundary (Yellow)")
    ax.plot(outer[:, 0], outer[:, 1], color="#FA0404", linewidth=2, zorder=3, label="Outer Boundary (Red)")

    # 3. Vẽ tim đường đua ban đầu
    ax.plot(centerline[:, 0], centerline[:, 1], color="#FFFFFF", linestyle="--", linewidth=0.5, zorder=4, label="Centerline")

    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6) # Bật grid mét dễ quan sát hành trình
    
    return ax


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(14, 10))
    ax = plot_track(ax=ax)
    
    plt.title("Silverstone 1948 - Track Layout (In Meters)", color="black", fontsize=13, pad=10)
    plt.xlabel("X Position (Meters)")
    plt.ylabel("Y Position (Meters)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()