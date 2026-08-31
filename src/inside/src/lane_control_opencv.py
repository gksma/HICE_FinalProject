#!/usr/bin/env python3
# -- coding: utf-8 --

# Lane Section 1, Tunnel Section 9

import rospy
from std_msgs.msg import Float32, String, Int8, Bool
from visualization_msgs.msg import MarkerArray

from pathlib import Path
import numpy as np
import argparse
import json
import time
import copy
import math

import warnings
warnings.simplefilter('ignore', np.RankWarning)

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, CAR_OFFSET

# Callback Functions

def callback_avoid_car(data):
    global avoid_car
    avoid_car = bool(data.data)


def calculate_angle(left_lane_lidar_points, right_lane_lidar_points, ld_level, ld_step):
    plotx = np.array([pt[0] for pt in left_lane_lidar_points])

    lefty = np.array([pt[1] for pt in left_lane_lidar_points])
    righty = np.array([pt[1] for pt in right_lane_lidar_points])

    waypoint = list()
    for i in range(len(plotx)):
        x = plotx[i]
        y = (lefty[i] + righty[i]) / 2
        waypoint.append((x, y))

    L = 1.04

    ''' 화면상에서 차량의 위치 (아마 카메라가 달린 위치로 계속 고정되지 않을까 싶습니다...) '''
    car_location_x, car_location_y = 0, 0
    
    # if ld_level == 'straight':
    #     target_index = 411
    #     distance = 1.0
    #     offset = 0.1
    # elif ld_level == 'curve':
    #     target_index = 137
    #     distance = 0.6
    #     offset = 0.2
    if ld_level == 'straight':
        target_index = 548
        distance = 1.2
        offset = 0.1
    elif ld_level == 'curve':
        # target_index = 205
        # distance = 0.7
        target_index = 548 - int(13.7*ld_step)
        distance = 1.2 - 0.02*ld_step
        offset = 0.2

    dx = waypoint[target_index][0] - car_location_x
    dy = waypoint[target_index][1]-offset - car_location_y
    temp_alpha = np.arctan2(dy, dx)

    radian = np.arctan(2 * L * np.sin(temp_alpha) / (distance))
    angle = radian*(180/np.pi)
    """ 차선 중간 경로 포인트 pure_pursuit 끝 """

    angle = max(-28, min(angle, 28))

    return angle, waypoint

def check_lane_control():
    pass


if __name__ == '__main__':
    rospy.init_node('LaneControlOpenCV', anonymous=True)

    # Variables
    src, dst, M = util.get_camera_bev_parameters()
    avoid_car = False
    previous_left_lane_lidar_points = None
    previous_right_lane_lidar_points = None
    left_lane_lidar_points = None
    right_lane_lidar_points = None
    road_width = 1.0
    ld_step = 0

    # ROS Publisher
    lane_vis_pub = rospy.Publisher("/lane_vis_pub", MarkerArray, queue_size=1)
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    vel_pub = rospy.Publisher('/insideKPH', Float32, queue_size=1)
    deg_pub = rospy.Publisher('/insideDeg', Float32, queue_size=1)
    # steering_angle_pub = rospy.Publisher('/visionDeg', Float32, queue_size=10)  # Vision Deg Publisher

    # ROS Subscriber
    rospy.Subscriber('/avoid_car', Int8, callback_avoid_car)


    while not rospy.is_shutdown():

        if avoid_car:
            print('Avoid Car Section')
            time.sleep(0.1)
            continue

        lane_data_str = rospy.wait_for_message('lane_opencv', String).data
        lane_data = json.loads(lane_data_str)
        
        left_lane_lidar_points = lane_data[0]
        right_lane_lidar_points = lane_data[1]

        print(right_lane_lidar_points[-1][1]-right_lane_lidar_points[0][1])
        if (right_lane_lidar_points[-1][1]-right_lane_lidar_points[0][1]) <= 0.4:
            ld_level = 'straight'
            ld_step = 0
        else:
            ld_level = 'curve'
            if ld_step < 25:
                ld_step += 1
            else:
                ld_step = 25
        print('ld_level :', ld_level)
        print('ld_step :', ld_step)

        angle, waypoint_lidar = calculate_angle(left_lane_lidar_points, right_lane_lidar_points, ld_level, ld_step)
        # print('angle :', angle)

        if angle >= 20 or angle <= -20:
            speed = 6
        else:
            speed = 8
        vel_pub.publish(speed)
        deg_pub.publish(angle)


        ### Visualization

        # Waypoint Visualization
        waypoint_vis_pt = [pt for i, pt in enumerate(waypoint_lidar) if i%10 == 0]
        ob = util.visualization_marker_array(waypoint_vis_pt, (0,255,0), 0.1, 0.1, 0.1)
        waypoint_vis_pub.publish(ob)

        # Lane Visualization
        lane_vis_points = [pt for i, pt in enumerate(left_lane_lidar_points + right_lane_lidar_points) if i%10 == 0]
        ob = util.visualization_marker_array(lane_vis_points, (255,255,255), 0.1, 0.1, 0.1)
        lane_vis_pub.publish(ob)
