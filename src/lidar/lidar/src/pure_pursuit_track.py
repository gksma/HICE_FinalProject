#!/usr/bin/env python
# -*- coding: utf-8 -*-

################################### 트랙 주행 중 조향각 계산을 위한 라이다 센서 기반 Pure Pursuit 노드 ###################################

import numpy as np
import math
import rospy

from std_msgs.msg import Float32, Int8
from visualization_msgs.msg import Marker
from mission.msg import PathInfo
from erp42_msgs.msg import DriveCmd, ModeCmd
from geometry_msgs.msg import PoseStamped
from ublox_msgs.msg import NavPVT

# Parameters
k = 0.22  # look forward gain (with gpsVel)
Ldc = 3.2  # 최적화 Parameter
WB = 1.04  # [m] wheel base of vehicle
MAX_SPEED = 12
MIN_SPEED = 3
MAX_BRAKE = 200
CONTROL_FREQUENCY = 60.0  # 제어 주파수
dt = 1.0 / CONTROL_FREQUENCY

# 차량이 따라 가야 할 경로 좌표들이 들어갈 리스트
path_x = []
path_y = []
state_h = 1
current_v = 0.0
cog = 0.0  # 차의 진행 방향
di_count = 0

# PID 제어를 위한 전역 변수
integral = 0.0
prev_error = 0.0
brake_integral = 0.0
brake_prev_error = 0.0

drive_msg = DriveCmd()

def navpvt_callback(msg):
    global current_v, cog
    current_v = msg.gSpeed * 0.0036  # mm/s 단위를 km/h로 변환
    cog = msg.heading * 1e-5
    cog = cog * math.pi / 180.0

class State:
    def __init__(self, x=-1.1, y=0.0, yaw=0.0, v=0.0):
        self.yaw = yaw
        self.v = v
        self.rear_x = x
        self.rear_y = y

    # 차량으로부터 Target Waypoint까지의 거리 계산
    def calc_distance(self, point_x, point_y):
        dx = self.rear_x - point_x
        dy = self.rear_y - point_y
        return math.hypot(dx, dy)  # 거리 값을 리턴함

class TargetCourse:
    def __init__(self, cx, cy):
        self.cx = cx  # 경로의 x 및 y 좌표 나타내는 list
        self.cy = cy
        self.old_nearest_point_index = None  # 이전에 선택한 가장 가까운 지점의 인덱스 저장하는 변수

    def search_target_index(self, state):
        # To speed up nearest point search, doing it at only first time.
        if self.old_nearest_point_index is None:  # 처음에는 None
            # search nearest point index
            dx = [state.rear_x - icx for icx in self.cx]
            dy = [state.rear_y - icy for icy in self.cy]
            d = np.hypot(dx, dy)

            if len(d) == 0:  # d 배열이 비어 있는지 확인
                rospy.logwarn("No points in the path. Can't determine target index.")
                return None, None

            ind = np.argmin(d)
            self.old_nearest_point_index = ind
        # 이전에 선택한 가장 가까운 지점을 기준으로 다음 타겟 지점을 찾는 과정
        else:
            ind = self.old_nearest_point_index
            distance_this_index = state.calc_distance(self.cx[ind], self.cy[ind])  # 현재 지점과의 거리
            while True:
                try:
                    distance_next_index = state.calc_distance(self.cx[ind + 1], self.cy[ind + 1])  # 다음 지점과의 거리
                except IndexError:
                    break

                if distance_this_index < distance_next_index + 1:
                    break

                if (ind + 1) < len(self.cx):
                    ind = ind + 1
                else:
                    ind = ind
                distance_this_index = distance_next_index
            self.old_nearest_point_index = ind

        if current_v >= 9:
            Ld = 6
        elif current_v >= 7:
            Ld = 5
        else:
            Ld = Ldc

        # search look ahead target point index
        while Ld > state.calc_distance(self.cx[ind], self.cy[ind]):  # look-ahead 거리 > 현재 지점과 다음 타켓 지점 사이의 거리보다 크면 다음 지점으로
            if (ind + 1) >= len(self.cx):  # 경로의 끝에 도달하면
                break  # not exceed goal
            ind += 1

        return ind, Ld

def pure_pursuit_steer_control(state, trajectory, pind):  # pind는 이전에 선택한 가장 가까운 지점의 인덱스
    ind, Ld = trajectory.search_target_index(state)

    if pind >= ind:  # 특정 지점 이후에 경로를 따라가도록 하기 위함
        ind = pind

    if ind < len(trajectory.cx):
        tx = trajectory.cx[ind]
        ty = trajectory.cy[ind]
    else:  # toward goal (이미 경로의 끝에 도달했다는 것)
        tx = trajectory.cx[-1]
        ty = trajectory.cy[-1]
        ind = len(trajectory.cx) - 1

    alpha = math.atan2(ty - state.rear_y, tx - state.rear_x)

    # 조향각 계산
    delta = math.atan2(2.0 * WB * math.sin(alpha), Ld) * -100

    return delta, ind, tx, ty

def state_callback(data):
    global state_h
    state_h = data.data

def tunnel_path_callback(data):
    global path_x, path_y
    path_x = data.x
    path_y = data.y

def Deg2KPH(Deg, V_max):
    theta_max = 28.169  # 최대 조향각 (도)
    deg_speed = MIN_SPEED + (V_max - MIN_SPEED) * (1 - (abs(Deg) / theta_max) ** 2)
    return deg_speed

def calculate_speed_control(target_speed, current_speed, dt):
    global integral, prev_error
    kp = 2.0
    ki = 0.5
    kd = 0.05
    error = target_speed - current_speed
    integral += error * dt
    integral = max(min(integral, 20.0), -20.0)
    derivative = (error - prev_error) / dt
    output = kp * error + ki * integral + kd * derivative
    prev_error = error
    return max(min(output, 50.0), -50.0)

def calculate_brake_control(speed_error, dt, current_speed):
    global brake_integral, brake_prev_error
    speed_ratio = current_speed / MAX_SPEED
    error_ratio = min(abs(speed_error) / MAX_SPEED, 1.0)
    base_kp = 7.0
    base_ki = 0.1
    base_kd = 0.1
    brake_kp = base_kp * (1.0 + speed_ratio * 0.5) * (1.0 + error_ratio * 0.3)
    brake_ki = base_ki * (1.0 - speed_ratio * 0.5) * (1.0 - error_ratio * 0.5)
    brake_kd = base_kd * (1.0 + speed_ratio * 0.3) * (1.0 + error_ratio * 0.2)
    max_integral = 500.0 * (1.0 + speed_ratio * 0.8)
    brake_integral += speed_error * dt
    brake_integral = max(min(brake_integral, max_integral), 0.0)
    brake_derivative = (speed_error - brake_prev_error) / dt
    brake_output = brake_kp * speed_error + brake_ki * brake_integral + brake_kd * brake_derivative
    brake_prev_error = speed_error
    final_brake = int(max(min(brake_output, MAX_BRAKE), 0))
    return final_brake

def aspeed(target_speed, current_speed, dt):
    global drive_msg, integral, prev_error, brake_integral, brake_prev_error
    speed_output = calculate_speed_control(target_speed, current_speed, dt)
    new_speed = max(min(current_speed + speed_output, MAX_SPEED), 0.0)
    brake_value = 0
    if current_speed - target_speed > 0:
        error = current_speed - target_speed
        speed_factor = 1.0 + (current_speed / MAX_SPEED) * 0.5
        error *= speed_factor
        brake_value = calculate_brake_control(error, dt, current_speed)
        if error > 1.0 and brake_value < 30:
            brake_value = 30
    else:
        brake_integral = 0.0
        brake_prev_error = 0.0
    if target_speed == 0:
        drive_msg.KPH = 0
        drive_msg.brake = MAX_BRAKE
    else:
        drive_msg.KPH = int(round(new_speed))
        drive_msg.brake = brake_value

def publish_Ctl(di):
    global drive_msg
    # 조향각 설정
    drive_msg.Deg = int(-di)
    # 메시지 발행
    drive_pub.publish(drive_msg)
    mode = ModeCmd()
    mode.EStop = 0x00
    mode.Gear = 0x00
    mode.MorA = 0x01
    mode_pub.publish(mode)
    # 디버깅 출력
    print('KPH:', drive_msg.KPH)
    print('Deg:', drive_msg.Deg)
    print('Brake:', drive_msg.brake)

if __name__ == '__main__':
    rospy.init_node("pure_pursuit_lidar", anonymous=True)

    rospy.Subscriber("/local_path", PathInfo, tunnel_path_callback)
    rospy.Subscriber("/state_ob", Int8, state_callback)
    rospy.Subscriber("/ublox_position_receiver/navpvt", NavPVT, navpvt_callback)

    drive_pub = rospy.Publisher("/erp42_serial/drive", DriveCmd, queue_size=1)
    mode_pub = rospy.Publisher("/erp42_serial/mode", ModeCmd,  queue_size=1)

    # visualization goal point
    goal_point_pub = rospy.Publisher("/target_point", Marker, queue_size=1)
    rate = rospy.Rate(CONTROL_FREQUENCY)

    # initial state
    while not rospy.is_shutdown():
        if state_h == 0:  # state_h = 0이면 긴급제동
            drive_msg.KPH = 0
            drive_msg.brake = MAX_BRAKE
            drive_msg.Deg = 0
            drive_pub.publish(drive_msg)
        else:
            if len(path_x) == 0:
                print('No Path')
            else:
                path_x = [x for x in path_x if x != 0.0]
                path_y = [y for y in path_y if y != 0.0]

                state = State(x=-1.1, y=0.0, yaw=0.0, v=5)
                # Calc control input
                target_course = TargetCourse(path_x, path_y)
                target_ind, _ = target_course.search_target_index(state)
                if target_ind is None:
                    continue  # 다음 루프로 건너뛰기

                try:  # 중점 안찍힐때 발생하는 오류 임시 조치
                    target_ind, _ = target_course.search_target_index(state)
                except ValueError:
                    continue

                di, target_ind, target_x, target_y = pure_pursuit_steer_control(state, target_course, target_ind)  #######조향각 도출

                target = Marker()
                target.header.frame_id = "velodyne"
                target.header.stamp = rospy.Time()
                target.id = 1
                target.type = 2
                target.pose.position.x = target_x
                target.pose.position.y = target_y
                target.pose.position.z = 1.0
                target.scale.x = 0.2
                target.scale.y = 0.2
                target.scale.z = 0.2
                target.color.a = 1.0
                target.color.r = 1.0
                target.color.g = 0
                target.color.b = 1.0
                target.lifetime = rospy.Duration(0.3)  ########target point vis

                di = di * 1.3
                di -= 3

                di = min(28, max(-28, di))  # 조향각 범위 제한

                # 목표 속도 계산
                target_vel = Deg2KPH(di, MAX_SPEED)
                # 속도 및 브레이크 제어 수행
                aspeed(target_vel, current_v, dt)

                if state_h == 1:
                    publish_Ctl(di)

                goal_point_pub.publish(target)

                # 현재 GPS 속도 출력
                print('GPS speed:', current_v)

        rate.sleep()
