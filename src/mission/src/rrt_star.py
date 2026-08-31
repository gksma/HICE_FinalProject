from scipy.interpolate import CubicSpline
import numpy as np
import math as m



class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.lenx = 0
        self.leny = 0
        self.parent = None
        self.cost = 0.0

class RRTStar:
    def __init__(self, start, goal, dist_to_connect=0.5, num_of_cand_node=7, path_len=20, arrive_dis=0.3, angle=28):
        self.start = start  # Node 객체
        self.goal = goal  # Node 객체
        self.dist_to_connect = dist_to_connect
        self.num_of_cand_node = num_of_cand_node
        self.path_len = path_len
        self.arrive = arrive_dis
        self.angle = m.radians(angle)
        self.start.parent = Node(-dist_to_connect, 0)
        self.parent_cand = [self.start]
        self.path = np.zeros((self.path_len, 1), dtype=object)
        self.obstacle_list = []
        self.lane_list = []
        self.combined_ob = []
        self.offset = 1
        self.lane_offset = 0.1
        self.min_dis_ob = 0.75
        self.parent = self.start

    def update_obstacles(self, obstacle_list):
        self.obstacle_list = obstacle_list
        self.update_combined_ob()

    def update_combined_ob(self):
        self.combined_ob = self.obstacle_list + self.lane_list

    def generate_random_node(self, node):
        obs = self.combined_ob
        cand_nodes = []
        t = m.atan2((node.y - node.parent.y), (node.x - node.parent.x))
        theta = t
        for i in range(self.num_of_cand_node):
            i_theta = self.angle * (i - ((self.num_of_cand_node - 1) / 2)) / ((self.num_of_cand_node - 1) / 2) + theta
            s = self.dist_to_connect

            cand_node = Node(node.x + s * m.cos(i_theta), node.y + s * m.sin(i_theta))
            cand_node.parent = node
            if any(np.hypot(cand_node.x - ob.x, cand_node.y - ob.y) < self.min_dis_ob for ob in obs):
                continue
            cand_nodes.append(cand_node)

        dis = [m.hypot(node.x - self.goal.x, node.y - self.goal.y) for node in cand_nodes]
        pairs = sorted(zip(cand_nodes, dis), key=lambda x: x[1])

        return pairs

    def find_path(self):
        for i in range(self.path_len):
            node = None

            if not self.parent_cand:
                # 부모 후보가 없으면 종료
                break

            for parent_node in self.parent_cand:
                pairs = self.generate_random_node(parent_node)
                nodes = [pair[0] for pair in pairs]

                if len(nodes) == 0:
                    continue
                else:
                    node = nodes[0]
                    break

            if node is None:
                # 노드를 찾을 수 없으면 종료
                break

            self.parent_cand = nodes

            dist_to_goal = m.hypot(self.goal.x - node.x, self.goal.y - node.y)

            if dist_to_goal < self.arrive + 1e-6:
                self.path[i][0] = node
                self.parent = node
                break
            else:
                if i == self.path_len - 1:
                    self.path[i][0] = node
                    self.parent = node
                    break
                else:
                    self.path[i][0] = node
                    self.parent = node

        path = []
        current_node = self.parent

        while current_node is not None:
            path.append((current_node.x, current_node.y))
            current_node = current_node.parent

        path.reverse()

        self.parent = self.start
        self.parent_cand = [self.start]

        return path

    def final_path(self):
        path = self.find_path()
        if not path or len(path) < 2:
            return None

        x = np.array([a[0] for a in path])
        y = np.array([a[1] for a in path])

        x_int = np.linspace(x[0], x[-1], num=20)
        try:
            cubic = CubicSpline(x, y)
            y_cubic = cubic(x_int)
        except ValueError:
            y_cubic = np.zeros(len(x_int))

        smoothed_path = list(zip(x_int, y_cubic))
        return smoothed_path
