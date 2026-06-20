from __future__ import division
import matplotlib.pyplot as plt
import numpy as np
import math

def compute_farthest_distance_to_block(robot_position, wall_areas):
    farthest_distance = 0
    farthest_point = None

    for wall_area in wall_areas:
        distance_to_wall, point_on_line = compute_max_distance_to_wall(robot_position, wall_area)

        if distance_to_wall > farthest_distance:
            farthest_distance = distance_to_wall
            farthest_point = point_on_line

    return farthest_distance, farthest_point

def compute_max_distance_to_wall(robot_position, wall_area):
    x, y = robot_position
    distances = {}
    distances_list = []

    for i in range(len(wall_area)):
        x1, y1 = wall_area[i]
        x2, y2 = wall_area[(i + 1) % len(wall_area)]  

        distance, point = point_to_line_segment_distance(x, y, x1, y1, x2, y2)
        
        distances[distance] = point
        distances_list.append(distance)

    farthest_dist = max(distances_list)
    farthest_point = distances[farthest_dist]

    return farthest_dist, farthest_point


def compute_min_distance_to_block(robot_position, wall_areas):
    min_distance = float('inf')
    max_distance = 0

    for wall_area in wall_areas:
        distance_to_wall, point_on_line = compute_distance_to_wall(robot_position, wall_area)

        if distance_to_wall < min_distance:
            min_distance = distance_to_wall
            closest_point = point_on_line

    return min_distance, closest_point

def compute_distance_to_wall(robot_position, wall_area):
    x, y = robot_position
    distances = {}
    distances_list = []

    for i in range(len(wall_area)):
        x1, y1 = wall_area[i]
        x2, y2 = wall_area[(i + 1) % len(wall_area)]

        distance, point = point_to_line_segment_distance(x, y, x1, y1, x2, y2)
        distances[distance] = point
        distances_list.append(distance)

    min_dist = min(distances_list)
    min_point = distances[min_dist]

    return min_dist, min_point

def point_to_line_segment_distance(x, y, x1, y1, x2, y2):
    length_squared = (x2 - x1)**2 + (y2 - y1)**2

    if length_squared == 0:
        return math.sqrt((x - x1)**2 + (y - y1)**2), [x1, y1]

    t = max(0, min(1, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / length_squared))
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)

    distance = math.sqrt((x - px)**2 + (y - py)**2)

    return distance, [px, py]

def plot_environment(robot_position, wall_areas):
    from shapely.geometry import Polygon
    
    # Khởi tạo khung hình
    fig, ax = plt.subplots(figsize=(14, 10))

    # 2. Lấy lại dữ liệu gốc từ file plot để tái tạo đồ họa chính xác
    from plot import load_track, generate_track_boundaries
    centerline = np.array(load_track())
    inner, outer = generate_track_boundaries(centerline, width=35)

    # 3. ĐỒ HỌA ĐẸP: Tô màu xám đậm cho mặt đường đua (asphalt)
    track_asphalt = Polygon(outer, [inner])
    x_out, y_out = track_asphalt.exterior.xy
    ax.fill(x_out, y_out, color="#887676", zorder=1, label="Track Surface")
    
    # XÓA HOẶC COMMENT ĐOẠN NÀY ĐỂ BỎ VÙNG INFIELD:
    for interior in track_asphalt.interiors:
        x_in, y_in = interior.xy
        ax.fill(x_in, y_in, color="#FFFFFF", zorder=2)

    # 4. Vẽ đường biên và tim đường chuẩn F1
    ax.plot(inner[:, 0], inner[:, 1], color="#FBFF00", linewidth=1.5, zorder=3, label="Inner Boundary")
    ax.plot(outer[:, 0], outer[:, 1], color="#FA0404", linewidth=1.5, zorder=3, label="Outer Boundary")
    ax.plot(centerline[:, 0], centerline[:, 1], color="#FFFFFF", linestyle="--", linewidth=0.5, zorder=4, label="Centerline")

    # THÊM: VẼ VẠCH ĐÍCH CÁCH ROBOT CHÍNH XÁC THEO MÉT (VÍ DỤ: 5 MÉT)
    # =================================================================
    # 1. Tìm điểm gần nhất trên đường tim (centerline) so với robot
    centerline_list = centerline.tolist()
    _, closest_center_point = compute_distance_to_wall(robot_position, centerline_list)
    
    # 2. Tìm index của điểm gần nhất đó
    closest_idx = min(range(len(centerline_list)), 
                      key=lambda i: math.sqrt((centerline_list[i][0]-closest_center_point[0])**2 + 
                                              (centerline_list[i][1]-closest_center_point[1])**2))
    
    # 3. Lấy điểm tiếp theo liền kề trên centerline để tính hướng đi của đường đua (Vector hướng)
    next_idx = (closest_idx + 1) % len(centerline_list)
    p1 = np.array(closest_center_point)
    p2 = np.array(centerline_list[next_idx])
    
    # Tính vector đơn vị hướng đi của đường đua
    direction_vector = p2 - p1
    norm = np.linalg.norm(direction_vector)
    if norm > 0:
        direction_vector = direction_vector / norm
        
    # 4. Đặt khoảng cách mong muốn bằng Mét (Ví dụ: muốn cách robot 5 mét)
    desired_distance_meters = 30.0  
    
    # Tính tọa độ tâm vạch đích mới bằng cách tịnh tiến dọc theo đường đua
    reference_point = p1 + direction_vector * desired_distance_meters
    
    # 5. Từ điểm dịch chuyển chuẩn này, tìm điểm trên biên trong và ngoài để kẻ vạch
    _, closest_inner = compute_distance_to_wall(reference_point.tolist(), inner.tolist())
    _, closest_outer = compute_distance_to_wall(reference_point.tolist(), outer.tolist())

    # Kẻ vạch caro trắng đen cắt ngang lòng đường đua ngay tại vị trí đó
    ax.plot([closest_inner[0], closest_outer[0]], [closest_inner[1], closest_outer[1]], 
            color="#FFFFFF", linewidth=2, linestyle="-", zorder=4, label="Start/Finish Line")
    ax.plot([closest_inner[0], closest_outer[0]], [closest_inner[1], closest_outer[1]], 
            color="#000000", linewidth=2, linestyle=":", zorder=4.5)

    # =================================================================
    # GIỮ NGUYÊN THUẬT TOÁN VẼ ROBOT VÀ ĐƯỜNG KHOẢNG CÁCH CỦA BẠN
    # =================================================================
    plt.scatter(robot_position[0], robot_position[1], color='green', marker='o', s=50, label='Robot', zorder=5)

    for i, wall_area in enumerate(wall_areas):
        _, closest_point = compute_distance_to_wall(robot_position, wall_area)
        lbl = "Shortest Vector" if i == 0 else ""
        plt.plot([robot_position[0], closest_point[0]], [robot_position[1], closest_point[1]], 
                 linestyle='--', color='cyan', linewidth=1, zorder=6, label=lbl)
        
    # =================================================================

    # 5. Cấu hình hiển thị trục và tiêu đề
    plt.title('Robot Navigation & F1 Track Environment', fontsize=13, pad=15)
    plt.xlabel('X-axis (Meters)')
    plt.ylabel('Y-axis (Meters)')
    
    plt.legend(loc="lower right")
    ax.set_axisbelow(False)
    plt.grid(True, linestyle=":", color="#3700FFDC", alpha=0.9)
    plt.axis('equal') 
    plt.show()


    # =================================================================

robot_position = [-510, -1112]

# 2. Import hàm từ file plot.py để lấy tọa độ map thực tế
from plot import load_track, generate_track_boundaries

centerline = load_track()
# Lấy ra 2 đường biên: inner (biên trong) và outer (biên ngoài)
inner_line, outer_line = generate_track_boundaries(centerline, width=35)

wall_areas = [inner_line.tolist(), outer_line.tolist()]


min_distance, point = compute_min_distance_to_block(robot_position, wall_areas)
max_distance, max_point = compute_farthest_distance_to_block(robot_position, wall_areas)
print("Minimum distance to wall:", min_distance, point)
print("Maximum distance to wall:", max_distance, max_point)

plot_environment(robot_position, wall_areas)