#!/usr/bin/env python
#-*- coding:utf-8 -*-

import rospy
from std_msgs.msg import Int8, Float32, String
from visualization_msgs.msg import MarkerArray
from object_detector.msg import ObjectInfo
from sensor_msgs.msg import Image, PointCloud2
import sensor_msgs.point_cloud2 as pc2
from cv_bridge import CvBridge

from ultralytics import YOLO
from sklearn.cluster import KMeans
from pathlib import Path
import numpy as np
import threading
import argparse
import time
import json
import cv2

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE, CAR_OFFSET, XM_PER_PIXEL

ROAD_WIDTH = 1.0
ROI = {'x':(0, 1.5), 'y':(-2, 1), 'z':(-0.3, 1)}
VEHICLE_INDEXES = [0, 1, 2, 3, 4, 5]
BASE_SPEED = 4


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


# Pure Pursuit 알고리즘을 사용한 조향각 계산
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
    
    target_index = 719
    distance = 1.45

    dx = waypoint[target_index][0] - car_location_x
    dy = waypoint[target_index][1] - car_location_y
    temp_alpha = np.arctan2(dy, dx)

    radian = np.arctan(2 * L * np.sin(temp_alpha) / (distance))
    angle = radian*(180/np.pi)
    """ 차선 중간 경로 포인트 pure_pursuit 끝 """

    angle = max(-28, min(angle, 28))

    return angle, waypoint




def calculate_car_closed():
    global pointcloud_msg

    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = car_model.predict(frame, verbose=False, conf=0.3)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]

        objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) if x > 0 and z > -0.4])
        img_points, _ = cv2.projectPoints(
            objPoints, rvec, tvec, cameraMatrix,
            np.array([0, 0, 0, 0], dtype=float))
        
        for i in range(len(img_points)):
            img_points[i][0][0] += 35  # Calibration 안맞는거 보정

        lidar_points = list()
        for i, box in enumerate(boxes):
            if classes[i] != 0:
                continue
            
            box = [int(pt) for pt in box]

            width = box[2] - box[0]
            height = box[3] - box[1]

            start = (int(box[0]+width*0.3), int(box[1]+height*0.2))
            end =  (int(box[2]-width*0.3), int(box[3]-height*0.2))

            lidar_points_x = list()
            lidar_points_y = list()
            for i in range(len(img_points)):
                x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
                if start[0] <= x <= end[0] and start[1] <= y <= end[1]:
                    lidar_points_x.append(objPoints[i][0])
                    lidar_points_y.append(objPoints[i][1])

            if len(lidar_points_x) != 0:
                x = sum(lidar_points_x) / len(lidar_points_x)
                y = sum(lidar_points_y) / len(lidar_points_y)
                lidar_points.append((x, y))
            
        print('lidar_points :', lidar_points)
        if len(lidar_points) > 0:
            distance_list = [util.calculate_distance((0,0), pt) for pt in lidar_points]
            print('Car :', min(distance_list))
            if min(distance_list) <= 2.8:
                break

        print('Wait For Car Closed..')

def wait_for_data():
    global pointcloud_msg

    while not rospy.is_shutdown():
        if not None in [pointcloud_msg]:
            return

        print('wait for subscribe data...')
        time.sleep(0.1)

def calculate_lane_window_zeros(b_img, dir):
    histogram = np.sum(b_img[int(b_img.shape[0] / 2):, :], axis=0)

    output = np.dstack((b_img, b_img, b_img)) * 255

    # 왼쪽 차선과 오른쪽 차선의 시작 x 좌표값 구하기
    midpoint = np.int32(histogram.shape[0] / 2)  # 히스토그램의 중간 부분 (이미지의 가로 방향)
    start_leftX = np.argmax(histogram[:midpoint])  # 왼쪽 부분에서 픽셀 값이 가장 많은 열을 왼쪽 차선의 시작 x값으로 설정
    start_rightX = np.argmax(histogram[midpoint:]) + midpoint  # 오른쪽 부분에서 픽세 값이 가장 많은 열을 오른쪽 차선의 시작 x값으로 설정

    num_windows = 30  # 슬라이딩 윈도우의 개수
    window_height = np.int32(b_img.shape[0] / num_windows)  # 슬라이딩 윈도우의 높이

    # 흑백 이미지 (채널=1)에서 0이 아닌 픽셀의 좌표를 찾음
    nonzero = b_img.nonzero()  # 0이 아닌 좌표값들의 리스트
    nonzeroy = np.array(nonzero[0])  # 0이 아닌 좌표값들의 y 좌표 리스트
    nonzerox = np.array(nonzero[1])  # 0이 아닌 좌표값들의 x 좌표 리스트

    # 왼쪽 차선과 오른쪽 차선의 현재 x 좌표를 시작 x 좌표로 설정
    current_leftX = start_leftX
    current_rightX = start_rightX

    # 윈도우 중심의 x좌표를 옮기기 위한 최소한의 차선 픽셀 수
    min_num_pixel = 25

    # 각 윈도우에서 찾은 차선 픽셀의 인덱스를 저장할 리스트 선언 및 초기화
    win_left_lane = []
    win_right_lane = []

    # 각 윈도우에 있는 픽셀 개수 리스트
    left_lane_pixel_num_list = list()
    right_lane_pixel_num_list = list()

    window_margin = 35  # 윈도우의 마진 (window_margin*2가 윈도우의 세로 길이)
    # 슬라이딩 윈도우를 하나씩 순회하며
    for window in range(num_windows):
        # 현재 윈도우의 위치와 크기를 정의하는 변수 선언 및 계산
        # 윈도우의 수직 위치
        win_y_low = b_img.shape[0] - (window + 1) * window_height  # y축 하단 좌표
        win_y_high = b_img.shape[0] - window * window_height  # y축 상단 좌표
        # 윈도우의 수평 위치
        win_leftx_min = current_leftX - window_margin  # 왼쪽 차선 x축 왼쪽 좌표
        win_leftx_max = current_leftX + window_margin  # 왼쪽 차선 x축 오른쪽 좌표
        win_rightx_min = current_rightX - window_margin  # 오른쪽 차선 x축 왼쪽 좌표
        win_rightx_max = current_rightX + window_margin  # 오른쪽 차선 x축 오른쪽 좌표

        cv2.rectangle(output, (win_leftx_min, win_y_low), (win_leftx_max, win_y_high), (0, 255, 0), 2)  # 왼쪽 차선
        cv2.rectangle(output, (win_rightx_min, win_y_low), (win_rightx_max, win_y_high), (0, 255, 0), 2)  # 오른쪽 차선


        # 현재 윈도우 내에서 non-zero 픽셀의 인덱스를 찾아 left_window_inds와 right_window_inds에 저장
        # 픽셀의 인덱스는 nonzeroy와 nonzerox의 인덱스 값
        left_window_inds = ((nonzeroy >= win_y_low) & (nonzeroy <= win_y_high) & (nonzerox >= win_leftx_min) & (
                nonzerox <= win_leftx_max)).nonzero()[0]
        right_window_inds = ((nonzeroy >= win_y_low) & (nonzeroy <= win_y_high) & (nonzerox >= win_rightx_min) & (
                nonzerox <= win_rightx_max)).nonzero()[0]

        # 찾은 픽셀의 인덱스를 각각의 리스트에 저장
        win_left_lane.append(left_window_inds)  # 왼쪽 차선
        win_right_lane.append(right_window_inds)  # 오른쪽 차선

        # 현재 왼쪽과 오른쪽 윈도우에 포함된 픽셀 개수 저장
        left_lane_pixel_num_list.append(len(left_window_inds))
        right_lane_pixel_num_list.append(len(right_window_inds))

        # 만약 현재 윈도우 내에서 찾은 픽셀의 개수가 min_num_pixel보다 많다면, 해당 픽셀들의 x 좌표의 평균 위치를 계산하여 다음 윈도우의 중심으로 조정함
        if len(left_window_inds) > min_num_pixel:
            current_leftX = np.int32(np.mean(nonzerox[left_window_inds]))
        if len(right_window_inds) > min_num_pixel:
            current_rightX = np.int32(np.mean(nonzerox[right_window_inds]))
    # 슬라이딩 윈도우 완료

    # 왼쪽 차선과 오른쪽 차선에서 찾은 차선 픽셀 인덱스들을 하나의 리스트로 결합함
    win_left_lane = np.concatenate(win_left_lane)
    win_right_lane = np.concatenate(win_right_lane)

    # 슬라이딩 윈도우 내에 아무런 픽셀이 없는 윈도우의 개수
    left_window_zero_count = sum(1 for element in left_lane_pixel_num_list if element == 0)
    right_window_zero_count = sum(1 for element in right_lane_pixel_num_list if element == 0)

    if dir == 'left':
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]
        output[lefty, leftx] = [255, 0, 0]
        return left_window_zero_count, output
    else:
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]
        output[righty, rightx] = [255, 0, 0]
        return right_window_zero_count, output


def change_using_hsv(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = cv2.inRange(frame, hsv_lower, hsv_upper)

    return result

def combine_hsv_canny(img_gray, binary_img_canny):
    flag = (img_gray!=0)|(binary_img_canny!=0)
    res = np.zeros_like(img_gray)
    res[flag] = 255

    return res

def warp_image(img, src, dst, size):
    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    warp_img = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)

    return warp_img, M, Minv

def calculate_car_passed():
    global obstacles

    # is_car_passed = False
    distance_list = [util.calculate_distance((0,0), pt) for pt in obstacles]
    if len(distance_list) > 0:
        print('min(distance_list) :', min(distance_list))
        if min(distance_list) > 3.0:
            is_car_passed = True
        else:
            is_car_passed = False
    else:
        is_car_passed = True

    # objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True)
    #                       if ROI['x'][0]<=x<=ROI['x'][1] and ROI['y'][0]<=x<=ROI['y'][1] and ROI['z'][0]<=x<=ROI['z'][1]])
    
    # print('len(objPoints) :', len(objPoints))
    # is_car_passed = False
    # if len(objPoints) < 10:
    #     is_car_passed = True

    return is_car_passed




if __name__ == '__main__':
    rospy.init_node('AvoidCarInside', anonymous=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # Variables
    src, dst, M = util.get_camera_bev_parameters()
    bridge = CvBridge()
    obstacles = list()
    first_passed = False
    second_passed = False
    started = False
    pointcloud_msg = None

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

    hsv_lower = np.array([0, 0, 153])
    hsv_upper = np.array([179, 17, 255])
    canny_low, canny_high = 200, 500

    car_model = YOLO('{}/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt'.format(Path.home()))
    car_model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher
    lane_vis_pub = rospy.Publisher("/lane_vis_pub", MarkerArray, queue_size=1)
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    vel_pub = rospy.Publisher('/insideKPH', Float32, queue_size=1)
    deg_pub = rospy.Publisher('/insideDeg', Float32, queue_size=1)
    avoid_car_pub = rospy.Publisher('/avoid_car', Int8, queue_size=1)
    
    
    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_obstacle)
    rospy.Subscriber('/velodyne_points', PointCloud2, callback_pointcloud)


    wait_for_data()
    print('Start!')
    while not rospy.is_shutdown():
        avoid_car_pub.publish(0)
        calculate_car_closed()
        avoid_car_pub.publish(1)

        first_passed = False
        second_passed = False
        step = 0
        # start_time = time.time()

        while not rospy.is_shutdown():
            image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
            frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

            lane_img = frame[int(CUT_ROAD_RATIO * IMAGE_HEIGHT):, :]  # 이미지의 하위 40%만 가져옴 (차선이 있는 부분)
            binary_img = change_using_hsv(lane_img)
            binary_img_canny = cv2.Canny(binary_img, canny_low, canny_high)
            binary_img = combine_hsv_canny(binary_img, binary_img_canny)

            warp_img, M, Minv = warp_image(binary_img, src, dst, (WARP_SIZE, WARP_SIZE))

            # if step == 0:
            #     if time.time() - start_time > 15:
            #         step += 1
            #         start_time = time.time()
            #         continue
            #     print('step 0, time :', time.time() - start_time)
            #     angle = 20

            if step == 0:
                zero_count = calculate_lane_window_zeros(warp_img, 'left')[0]
                if zero_count <= 5:
                    step += 1
                    start_time = time.time()
                    continue
                angle = 28

            elif step == 1:
                if time.time() - start_time > 2.5:
                    step += 1
                    start_time = time.time()
                    continue
                print('step 1, time :', time.time() - start_time)
                angle = -28

            elif step == 2:
                if time.time() - start_time > 3:
                    step += 1
                    start_time = time.time()
                    continue
                print('step 1, time :', time.time() - start_time)
                angle = 0

            elif step == 3:
                lane_data_str = rospy.wait_for_message('/lane_opencv', String).data
                lane_data = json.loads(lane_data_str)
                right_lane_lidar_points = lane_data[1]

                if right_lane_lidar_points[0][1] > -0.4:
                    step += 1
                    start_time = time.time()
                    continue
                angle = 0

                # zero_count = calculate_lane_window_zeros(warp_img, 'right')[0]
                # if zero_count <= 2:
                #     step += 1
                #     start_time = time.time()
                #     continue
                # angle = 0

            # elif step == 3:
            #     zero_count = calculate_lane_window_zeros(warp_img, 'right')[0]
            #     if zero_count <= 2:
            #         step += 1
            #         start_time = time.time()
            #         continue
            #     # print('step 3, time :', time.time() - start_time)
            #     angle = -28

            # elif step == 4:
            #     if time.time() - start_time > 3:
            #         step += 1
            #         start_time = time.time()
            #         continue
            #     print('step 4, time :', time.time() - start_time)
            #     angle = 0

            elif step == 4:
                if time.time() - start_time > 3:
                    step += 1
                    start_time = time.time()
                    continue
                print('step 5, time :', time.time() - start_time)
                angle = 28

            else:
                break

            print('step :', step)
            vel_pub.publish(BASE_SPEED)
            deg_pub.publish(angle)

