#!/usr/bin/env python3
# -- coding: utf-8 --

# Lane Section 1, Tunnel Section 9

import rospy
from std_msgs.msg import Float32, String, Int32, Bool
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




def calculate_angle(left_lane_lidar_points, right_lane_lidar_points):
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
    
    ''' Ld에 해당하는 mid_points[] 내의 점 인덱스 '''
    target_index = 719

    ''' Ld에 해당하는 mid_points[] 내의 점과 차량과의 실제 거리 (화면이 실제와 몇대몇 비율인지 알아야 할거 같음) '''
    distance = 1.6

    dx = waypoint[target_index][0] - car_location_x
    dy = waypoint[target_index][1] - car_location_y
    temp_alpha = np.arctan2(dy, dx)

    radian = np.arctan(2 * L * np.sin(temp_alpha) / (distance))
    angle = radian*(180/np.pi)
    """ 차선 중간 경로 포인트 pure_pursuit 끝 """

    angle = max(-28, min(angle, 28))

    return angle, waypoint




if __name__ == '__main__':
    rospy.init_node('lane_control', anonymous=True)

    # Variables
    src, dst, M = util.get_camera_bev_parameters()
    previous_left_lane_lidar_points = None
    previous_right_lane_lidar_points = None
    left_lane_lidar_points = None
    right_lane_lidar_points = None
    road_width = 1.0

    # ROS Publisher
    lane_vis_pub = rospy.Publisher("/lane_vis_pub", MarkerArray, queue_size=1)
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    vel_pub = rospy.Publisher('/insideKPH', Float32, queue_size=1)
    deg_pub = rospy.Publisher('/insideDeg', Float32, queue_size=1)
    # steering_angle_pub = rospy.Publisher('/visionDeg', Float32, queue_size=10)  # Vision Deg Publisher

    # ROS Subscriber


    while not rospy.is_shutdown():

        previous_left_lane_lidar_points = copy.deepcopy(left_lane_lidar_points)
        previous_right_lane_lidar_points = copy.deepcopy(right_lane_lidar_points)

        lane_data = rospy.wait_for_message('lane_data_publisher', String)
        lanes_xys = json.loads(lane_data.data)
        lanes_xys = [[(x, y - int(CUT_ROAD_RATIO * IMAGE_HEIGHT)) for x, y in lane] for lane in lanes_xys]

        ret_val = util.get_current_lane_lidar_points(lanes_xys, M, virtual_lane_width=1.2)
        if ret_val is None:
            if left_lane_lidar_points is None or right_lane_lidar_points is None:
                continue
        else:
            left_lane_lidar_points, right_lane_lidar_points = ret_val

        angle, waypoint_lidar = calculate_angle(left_lane_lidar_points, right_lane_lidar_points)

        # steering_angle_pub.publish(angle)
        print('angle :', angle)

        if angle==28 or angle==-28:
            speed = 4
        else:
            speed = 6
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