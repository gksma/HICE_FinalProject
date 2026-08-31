#!/usr/bin/env python3
# -- coding: utf-8 --

# Lane Section 1, Tunnel Section 9

import rospy
from std_msgs.msg import Float32, String, Int32, Bool
from visualization_msgs.msg import MarkerArray
from object_detector.msg import ObjectInfo
from sensor_msgs.msg import Image, PointCloud2
import sensor_msgs.point_cloud2 as pc2
from cv_bridge import CvBridge

from ultralytics import YOLO
from pathlib import Path
import numpy as np
import argparse
import json
import time
import copy
import math
import cv2

import warnings
warnings.simplefilter('ignore', np.RankWarning)

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, CAR_OFFSET, WARP_SIZE

STOP_DISTANCE = 2
HUMAN_IDX = 6

# Callback Functions

def callback_pointcloud(data):
    global pointcloud_msg
    pointcloud_msg = data

def callback_obstacle(msg):
    global obstacles

    obstacle_list = []

    cx = msg.centerX
    cy = msg.centerY

    for i in range(msg.objectCounts):
        center_x = cx[i]
        center_y = cy[i]

        obstacle_list.append((center_x, center_y))

    obstacles = obstacle_list

def wait_for_data():
    global pointcloud_msg

    while not rospy.is_shutdown():
        if not None in [pointcloud_msg]:
            return

        print('wait for subscribe data...')
        time.sleep(0.1)


if __name__ == '__main__':
    rospy.init_node('StopHumanInside', anonymous=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # Variables
    src, dst, M = util.get_camera_bev_parameters()
    is_stop_human = False
    pointcloud_msg = None
    obstacles = list()
    bridge = CvBridge()

    # Camera and LIDAR parameters
    rvec = np.array([[-0.05578533, -0.99827818, -0.01812908],
    [ 0.14790644,  0.00969451, -0.98895384],
    [ 0.9874268,  -0.05785053,  0.14711096]]
    )

    tvec = np.array([[ 0.01902152],
    [ 0.04891112],
    [-0.01215745]])

    cameraMatrix = np.array([[759.63868072,   0.,         633.25037   ],
    [  0.,         763.35336903, 367.11064456],
    [  0.,           0.,           1.        ]]
    )

    model = YOLO('{}/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt'.format(Path.home()))
    model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher
    stop_pub = rospy.Publisher('/obstacle_stop', Int32, queue_size=1)
    human_vis_pub = rospy.Publisher('/human_vis_pub', MarkerArray, queue_size=1)
    
    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_obstacle)
    rospy.Subscriber('/velodyne_points', PointCloud2, callback_pointcloud)

    wait_for_data()
    print('Started!!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
        
        result = model.predict(frame, verbose=False)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf*100) for conf in result.boxes.conf]

        # Lane OpenCV
        lane_data_str = rospy.wait_for_message('/lane_opencv', String).data
        lane_data = json.loads(lane_data_str)
        left_lane_lidar_points = lane_data[0]
        right_lane_lidar_points = lane_data[1]

        left_lane_lidar_fit = util.fit_polynomial(left_lane_lidar_points, 3)
        right_lane_lidar_fit = util.fit_polynomial(right_lane_lidar_points, 3)

        objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) if x > 0])
        img_points, _ = cv2.projectPoints(
            objPoints, rvec, tvec, cameraMatrix,
            np.array([0, 0, 0, 0], dtype=float))
        
        for i in range(len(img_points)):
            img_points[i][0][0] += 35  # Calibration 안맞는거 보정

        # 모든 PointCloud 표시
        for i in range(len(img_points)):
            try:
                x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:  # 좌표가 이미지 범위 내에 있는지 확인
                    cv2.circle(frame, (x, y), 1, (255, 0, 255), 1)
            except Exception as e:
                rospy.logerr(f"Error drawing circle at img_points[{i}]: {img_points[i]}, Error: {e}")

        human_idxes = list()
        for i, class_ in enumerate(classes):
            if class_ == HUMAN_IDX:
                human_idxes.append(i)

        human_points_temp = list()
        for i in human_idxes:
            box = [int(pt) for pt in boxes[i]]

            width = box[2] - box[0]
            height = box[3] - box[1]

            start = (int(box[0]+width*0.3), int(box[1]+height*0.2))
            end =  (int(box[2]-width*0.3), int(box[3]-height*0.2))

            cv2.rectangle(frame, start, end, (0,255,0), 2)

            image_points_x = list()
            image_points_y = list()
            lidar_points_x = list()
            lidar_points_y = list()
            for i in range(len(img_points)):
                x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
                if start[0] <= x <= end[0] and start[1] <= y <= end[1]:
                    image_points_x.append(x)
                    image_points_y.append(y)
                    lidar_points_x.append(objPoints[i][0])
                    lidar_points_y.append(objPoints[i][1])

            if len(lidar_points_x) != 0:
                image_x = int(sum(image_points_x) / len(image_points_x))
                image_y = int(sum(image_points_y) / len(image_points_y))
                x = sum(lidar_points_x) / len(lidar_points_x)
                y = sum(lidar_points_y) / len(lidar_points_y)
                human_points_temp.append((x, y))
                cv2.circle(frame, (image_x, image_y), 3, (0,255,0), 3)
                cv2.putText(frame, '({}, {})'.format(x,y), (int(box[0]+20), int(box[1]-20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        obstacles_temp = copy.deepcopy(obstacles)
        human_points = list()
        if len(obstacles_temp) > 0:
            for human_pt in human_points_temp:
                distance_list = [util.calculate_distance(pt, human_pt) for pt in obstacles_temp]
                if min(distance_list) <= 1.0:
                    min_idx = np.argmin(distance_list)
                    human_points.append(obstacles_temp[min_idx])
            

        is_stop_human = False
        for pt in obstacles_temp:
            if np.polyval(right_lane_lidar_fit, pt[0])-0.3 <= pt[1] <= np.polyval(left_lane_lidar_fit, pt[0])+0.3 and util.calculate_distance((0,0), pt) <= STOP_DISTANCE:
                is_stop_human = True
        # for pt in human_points:
        #     if np.polyval(right_lane_lidar_fit, pt[0])-0.3 <= pt[1] <= np.polyval(left_lane_lidar_fit, pt[0])+0.3 and util.calculate_distance((0,0), pt) <= 2:
        #         is_stop_human = True

        stop_pub.publish(int(is_stop_human))
        if is_stop_human:
            print('Stop!!')

        ### Visuallization

        # Human Visualization
        ob = util.visualization_marker_array(human_points, (230, 192, 134), 0.5, 0.5, 0.5)
        human_vis_pub.publish(ob)

        if args.vis:
            cv2.imshow('frame', frame)
            if cv2.waitKey(25) == ord('q'):
                break
