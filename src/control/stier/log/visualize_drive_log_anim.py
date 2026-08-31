import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import math

class InteractivePlot:
    def __init__(self, file_path_rddf, file_path_drive):
        self.file_path_rddf = file_path_rddf
        self.file_path_drive = file_path_drive
        self.path = self.get_path_from_file(file_path_drive)
        self.current_index = 0
        
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.plot_rddf()
        self.plot_current_path()
        self.setup_plot()
        
        self.xlim = self.ax.get_xlim()
        self.ylim = self.ax.get_ylim()
        
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        
        plt.show()
    
    def get_path_from_file(self, file_path):
        path = []
        with open(file_path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                try:
                    x, y = float(parts[1]), float(parts[2])
                    heading = float(parts[3])
                    cmd_steer = float(parts[4])
                    feedback_steer = float(parts[5])
                    target_x = float(parts[6])
                    target_y = float(parts[7])
                    path.append((x, y, heading, cmd_steer, feedback_steer, target_x, target_y))
                except ValueError:
                    continue
        return path
    
    def plot_rddf(self):
        path = self.get_rddf_from_file(self.file_path_rddf)
        x_vals, y_vals = zip(*path)
        self.ax.scatter(x_vals, y_vals, color='black', s=5, label='RDDF')
        self.ax.plot(x_vals, y_vals, linestyle='-', color='black')
    
    def get_rddf_from_file(self, file_path):
        path = []
        with open(file_path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                try:
                    x, y = float(parts[0]), float(parts[1])
                    path.append((x, y))
                except ValueError:
                    continue
        return path
    
    def plot_current_path(self):
        if not self.path:
            return
        
        self.xlim = self.ax.get_xlim()
        self.ylim = self.ax.get_ylim()
        
        self.ax.cla()
        self.plot_rddf()
        
        x_vals, y_vals, heading_vals, cmd_steer_vals, feedback_steer_vals, target_x_vals, target_y_vals= zip(*self.path[:self.current_index + 1])
        self.ax.scatter(x_vals, y_vals, color='blue', s=5, label='Path')
        self.ax.plot(x_vals, y_vals, linestyle='-', color='blue')
        
        if self.current_index > 0:
            x, y, heading, cmd_steer, feedback_steer, target_x, target_y = self.path[self.current_index]
            arrow_length = 0.1
            dx = arrow_length * np.cos(-heading) * cmd_steer
            dy = arrow_length * np.sin(-heading) * cmd_steer
            self.ax.arrow(x, y, dx, dy, head_width=0.05, head_length=0.05, fc='red', ec='red')

            arrow_length = 0.1
            dx = arrow_length * np.cos(math.pi/2 - heading) 
            dy = arrow_length * np.sin(math.pi/2 -heading) 
            self.ax.arrow(x, y, dx, dy, head_width=0.05, head_length=0.05, fc='blue', ec='blue')

            self.ax.scatter(target_x, target_y, color='red', s=20, label='Path')
        
        self.ax.set_xlim(self.xlim)
        self.ax.set_ylim(self.ylim)
        self.setup_plot()
        self.fig.canvas.draw_idle()
    
    def on_key_press(self, event):
        if event.key == "up":
            self.next_point()
        elif event.key == "down":
            self.prev_point()
    
    def next_point(self):
        if self.current_index < len(self.path) - 1:
            self.current_index += 1
            self.plot_current_path()
    
    def prev_point(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.plot_current_path()
    
    def setup_plot(self):
        self.ax.set_xlabel('X Coordinate')
        self.ax.set_ylabel('Y Coordinate')
        self.ax.set_title('Interactive Path Plot')
        self.ax.xaxis.set_major_locator(ticker.MultipleLocator(1))  
        self.ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
        self.ax.legend()
        self.ax.grid(True)
        self.ax.set_aspect('equal')

if __name__ == "__main__":
    file_path_rddf = "filtered_2025-2-19_20-49_rddf-bb-01.txt"
    file_path_drive = "0305_1541.txt"
    InteractivePlot(file_path_rddf, file_path_drive)