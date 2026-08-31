import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

def plot_coordinates_from_file(file_path, file_path2):
    
    coordinates2 = []
    # 파일 읽기
    with open(file_path2, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    x, y = float(parts[0]), float(parts[1])
                    coordinates2.append((x, y))
                except ValueError:
                    continue
    
    if not coordinates2:
        print("No valid coordinates found in the file.")
        return
    
    # x, y 좌표 분리
    x_vals, y_vals = zip(*coordinates2)
    
    # 그래프 설정
    fig, ax = plt.subplots(figsize=(10, 10))
    scatter = ax.scatter(x_vals, y_vals, color='yellow', picker=True)
    ax.plot(x_vals, y_vals, linestyle='-', markersize=2, label='Tracker Path')

    coordinates = []
    
    # 파일 읽기
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    x, y = float(parts[0]), float(parts[1])
                    coordinates.append((x, y))
                except ValueError:
                    continue
    
    if not coordinates:
        print("No valid coordinates found in the file.")
        return
    
    # x, y 좌표 분리
    x_vals, y_vals = zip(*coordinates)
    
    # 그래프 설정
    #fig, ax = plt.subplots(figsize=(10, 10))
    scatter = ax.scatter(x_vals, y_vals, color='blue', picker=True)
    ax.plot(x_vals, y_vals, linestyle='-', markersize=2, label='RDDF')
    
    # 시작점에 빨간 점 표시
    ax.scatter(x_vals[0], y_vals[0], color='red', s=50, label='Start Point')
    
    # 마우스 이벤트 핸들러 추가
    annot = ax.annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"), arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)
    
    def on_pick(event):
        idx = event.ind[0]
        x, y = x_vals[idx], y_vals[idx]
        annot.xy = (x, y)
        annot.set_text(f"Idx: {idx}")
        annot.set_visible(True)
        fig.canvas.draw_idle()
    
    fig.canvas.mpl_connect("pick_event", on_pick)
    
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title('Coordinate Path Plot')
    ax.legend()
    ax.grid(True)
    plt.show()


################################################################################


def get_rddf_from_file(file_path):
    path = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if True:
                try:
                    x, y = float(parts[0]), float(parts[1])
                    path.append((x, y))
                except ValueError:
                    continue
    
    if not path:
        print("No valid coordinates found in the file.")
        return
    
    return path

def get_path_from_file(file_path):
    path = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if True:
                try:
                    x, y = float(parts[1]), float(parts[2])
                    heading = float(parts[3])
                    cmd_steer = float(parts[4])
                    feedback_steer = float(parts[5])
                    path.append((x, y, heading, cmd_steer, feedback_steer))
                except ValueError:
                    continue
    
    if not path:
        print("No valid coordinates found in the file.")
        return
    
    return path

def plot_rddf(path, ax, options):
    # read options
    label = None
    if "label" in options:
        label = str(options["label"])

    color = None
    if "color" in options:
        color = options["color"]

    plot_start = False
    if "plot_start" in options:
        plot_start = options["plot_start"]

    # x, y 좌표 분리
    x_vals, y_vals = zip(*path)
    
    # 그래프 설정
    #scatter = ax.scatter(x_vals, y_vals, color=color, picker=True, s=5)
    ax.plot(x_vals, y_vals, linestyle='-', markersize=2, label=label, color=color)
    
    # 시작점에 빨간 점 표시
    if plot_start:
        ax.scatter(x_vals[0], y_vals[0], color='red', s=50, label='Start Point('+label+')')
    
    return

def plot_path(path, ax, options):
    # read options
    label = options.get("label", None)
    color = options.get("color", None)
    plot_start = options.get("plot_start", False)
    arrow_length = options.get("arrow_length", 0.1)  # 화살표 길이 설정
    
    # x, y, heading 분리
    x_vals, y_vals, heading_vals, cmd_steer_vals, feedback_steer_vals = zip(*path)
    
    # 그래프 설정
    #scatter = ax.scatter(x_vals, y_vals, color=color, picker=True, s=5)
    ax.plot(x_vals, y_vals, linestyle='-', markersize=2, label=label, color=color, alpha=0.5)
    
    # 시작점에 빨간 점 표시
    if plot_start:
        ax.scatter(x_vals[0], y_vals[0], color='red', s=50, label=f'Start Point({label})')
    """
    # 방향 벡터(화살표) 추가
    for x, y, heading in zip(x_vals, y_vals, heading_vals):
        corrected_heading = np.pi / 2 - heading  # 기준 변환 적용
        dx = arrow_length * np.cos(corrected_heading)
        dy = arrow_length * np.sin(corrected_heading)
        ax.arrow(x, y, dx, dy, head_width=0.05, head_length=0.05, fc=color, ec=color)

    
    for x, y, heading, steer in zip(x_vals, y_vals, heading_vals, cmd_steer_vals):
        corrected_heading = - heading  # 기준 변환 적용
        dx = arrow_length * np.cos(corrected_heading) * steer/2
        dy = arrow_length * np.sin(corrected_heading) * steer/2
        ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.05, fc="red", ec="red")
    
    x_prev = 0
    y_prev = 0
    color_list = ["#000000", "#402f00", "#805e00", "#bf8c00", "#ffbb00", "#ffc933", "#ffd666"]
    color_idx = 0
    for x, y, heading, steer in zip(x_vals, y_vals, heading_vals, feedback_steer_vals):
        if x == x_prev and y == y_prev:
            color_idx = min(color_idx + 1, 6)
        else:
            color_idx = 0
        corrected_heading = - heading  # 기준 변환 적용
        dx = arrow_length * np.cos(corrected_heading) * (steer-500)*(25/300)/2
        dy = arrow_length * np.sin(corrected_heading) * (steer-500)*(25/300)/2
        ax.arrow(x, y, dx, dy, head_width=0.05, head_length=0.05, fc=color_list[color_idx], ec=color_list[color_idx])
        x_prev = x
        y_prev = y
    """
    
    return



def plot_path_from_file(file_path, ax, options):
    path = get_path_from_file(file_path)
    plot_path(path, ax, options)
    return

def plot_rddf_from_file(file_path, ax, options):
    path = get_rddf_from_file(file_path)
    plot_rddf(path, ax, options)
    return


def main():
    fig, ax = plt.subplots(figsize=(10, 10))

    

    # plot drive case

    
    file_path_drive = "0309_2235.txt"
    options_drive = {
        "label" : file_path_drive,
        "color" : "green",
        "start_point" : False
    }
    plot_path_from_file(file_path_drive, ax, options_drive)
    
    file_path_drive = "0309_2230.txt"
    options_drive = {
        "label" : file_path_drive,
        "color" : "blue",
        "start_point" : False
    }
    plot_path_from_file(file_path_drive, ax, options_drive)
    
    file_path_drive = "0309_2225.txt"
    options_drive = {
        "label" : file_path_drive,
        "color" : "yellow",
        "start_point" : False
    }
    plot_path_from_file(file_path_drive, ax, options_drive)

    file_path_drive = "0309_2219.txt"
    options_drive = {
        "label" : file_path_drive,
        "color" : "orange",
        "start_point" : False
    }
    plot_path_from_file(file_path_drive, ax, options_drive)

    file_path_rddf = "rddf_pg-jeju.txt"
    options_rddf = {
        "label" : file_path_rddf,
        "color" : "black",
        "start_point" : True
    }
    plot_rddf_from_file(file_path_rddf, ax, options_rddf)
    
    
    # setup ax
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title('RDDF Path Plot')
    # axis tick
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))  
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal')

    plt.savefig("rddf_pg-jeju_0309", dpi=600, bbox_inches='tight')  # 300 DPI로 저장
    plt.show()
    
    return

if __name__ == "__main__":
    main()
