#!/usr/bin/env python
#-*- coding:utf-8 -*-

import rospy
from std_msgs.msg import String, Int8
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from sklearn.cluster import KMeans
from pathlib import Path
import numpy as np
import argparse
import json
import time
import cv2

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import WARP_SIZE, CUT_ROAD_RATIO, IMAGE_HEIGHT

LANE_WIDTH = 0.9

def callback_avoid_car(data):
    global avoid_car
    avoid_car = bool(data.data)

# region threshold

# 역할 : 특정 채널의 이미지를 받아서 임계값에 해당하는 픽셀만 추출한 이미지를 생성하여 반환함
# 인자 : ch - 특정 채널의 이미지, thresh - 채널 임계값
# 리턴 값 : 임계값 범위에 있는 값만 255로 설정한 이미지
def ch_thresh(ch, thresh=(80, 255)):
    binary = np.zeros_like(ch)
    binary[(ch > thresh[0]) & (ch <= thresh[1])] = 255  # 임계값 범위에 해당하는 픽셀의 값을 255로 설정

    return binary

# main에서 호출하는 함수
# 역할 : 차선 부분의 이미지를 받아 HSL 연산한 결과 이미지를 반환함
# 인자 : img - 현재 비디오 프레임의 이미지 중 차선이 있는 하위 40% 부분,
#        th_h - H 채널의 임계값, th_l - L 채널의 임계값, th_s - S 채널의 임계값
# 리턴 값 : HSL 연산을 한 결과 이미지
def hls_combine(img, th_h, th_l, th_s):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)  # 이미지를 BGR 채널에서 HSL 채널로 변경

    H = hls[:, :, 0]  # 이미지에서 각 픽셀의 H 값만 뽑아오기
    L = hls[:, :, 1]  # 이미지에서 각 픽셀의 L 값만 뽑아오기
    S = hls[:, :, 2]  # 이미지에서 각 픽셀의 S 값만 뽑아오기

    h_img = ch_thresh(H, th_h)  # H 채널에 대한 연산
    l_img = ch_thresh(L, th_l)  # L 채널에 대한 연산
    s_img = ch_thresh(S, th_s)  # S 채널에 대한 연산

    hls_combine = np.zeros_like(s_img).astype(np.uint8)
    # H 채널과 L 채널과 S 채널 결합
    # 1번째 부분 : S 채널이 특정 임계값을 넘고 (1 초과), L 채널이 0인 경우
    # 2번째 부분 : S 채널이 0이고, H 채널과 L 채널이 특정 임계값을 넘는 (1 초과) 경우
    hls_combine[((s_img > 1) & (l_img == 0)) | ((s_img == 0) & (h_img > 1) & (l_img > 1))] = 255

    return hls_combine

def combine_hsl_canny(img_gray, binary_img_canny):
    flag = (img_gray!=0)|(binary_img_canny!=0)
    res = np.zeros_like(img_gray)
    #binary_img = (binary_img_hls + binary_img_canny)/2
    #binary_img[binary_img != 0] = 255
    res[flag] = 255

    return res

def get_binary_image_clustering(kmeans, frame):
    pixels = frame.reshape((-1, 3))

    kmeans.fit(pixels)
    centers = kmeans.cluster_centers_
    white_cluster = np.argmax(np.sum(centers, axis=1))

    binary_image = np.where(kmeans.labels_ == white_cluster, 255, 0)
    binary_image = binary_image.reshape(frame.shape[:2]).astype(np.uint8)

    return binary_image

# endregion threshold


# region finding_lines


# region 원근 변환

# 역할 : 원근 변환된 이미지를 생성해서 반환함
# 인자 : img - 차선 부분 이미지를 edge 검출 연산 한 이미지,
#       src - 원본 이미지의 source 좌표, dst - 원근 변환 결과 이미지의 destination 좌표,
#       size - 원근 변환 결과 이미지의 크기
# 리턴 값 : warp_img - 원근 변환된 이미지, M - 원근 변환 행렬, Minv - 역원근 변환 행렬
def warp_image(img, src, dst, size):
    M = cv2.getPerspectiveTransform(src, dst)  # 원근 변환 행렬 계산
    Minv = cv2.getPerspectiveTransform(dst, src)  # 역원근 변환 행렬 계산
    # 투영 변환을 적용하여 원근 변환된 이미지 생성
    warp_img = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)

    # 원근 변환 이미지에서 차량 부분 제거
    # warp_img[580:720, 230:480] = 0
    # warp_img[630:720, 480:540] = 0

    return warp_img, M, Minv


# endregion 원근 변환

# region 차선 찾기

# 역할 : 원근 변환한 이미지를 받아 차선을 검출함
# 인자 : b_img - (edge 검출 연산한 이미지에 대해) 원근 변환한 이미지,
#        left_line - 왼쪽 차선 객체, right_line - 오른쪽 차선 객체
#       xm_per_pix : x 1픽셀 당 m 값, ym_per_pix : y 1픽셀 당 m 값
# 리턴 값 : 원근 변환한 이미지에서 차선을 표현한 이미지
def find_LR_lines(b_img, previous_start_rightX, previous_start_leftX, is_started):
    global avoid_car

    # 원근 변환한 이미지에 대해 세로방향 하위 절반 부분만 가지고 히스토그램을 계산함
    # 히스토그램은 각 열의 픽셀 합계 (세로방향 픽셀 합계)
    histogram = np.sum(b_img[int(b_img.shape[0] / 2):, :], axis=0)

    output = np.dstack((b_img, b_img, b_img)) * 255

    # 왼쪽 차선과 오른쪽 차선의 시작 x 좌표값 구하기
    midpoint = np.int32(histogram.shape[0] / 2)  # 히스토그램의 중간 부분 (이미지의 가로 방향)
    start_leftX = np.argmax(histogram[:midpoint])  # 왼쪽 부분에서 픽셀 값이 가장 많은 열을 왼쪽 차선의 시작 x값으로 설정
    start_rightX = np.argmax(histogram[midpoint:]) + midpoint  # 오른쪽 부분에서 픽세 값이 가장 많은 열을 오른쪽 차선의 시작 x값으로 설정

    if avoid_car:
        previous_start_rightX = None

    if previous_start_rightX is not None:
        if abs(previous_start_rightX - start_rightX) >= 30:
            start_rightX = previous_start_rightX
    # else:
    #     start_rightX = 540
    


    if previous_start_leftX is not None:
        if abs(previous_start_leftX - start_leftX) >= 30:
            start_leftX = previous_start_leftX
    else:
        start_leftX = 180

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

    window_margin = 30  # 윈도우의 마진 (window_margin*2가 윈도우의 세로 길이)
    intercept_count = 0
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

        if win_leftx_min==win_rightx_min and win_leftx_max==win_rightx_max:
            intercept_count += 1

        cv2.rectangle(output, (win_leftx_min, win_y_low), (win_leftx_max, win_y_high), (0, 255, 0), 2)  # 왼쪽 차선
        cv2.rectangle(output, (win_rightx_min, win_y_low), (win_rightx_max, win_y_high), (0, 255, 0), 2)  # 오른쪽 차선


        # 현재 윈도우 내에서 non-zero 픽셀의 인덱스를 찾아 left_window_inds와 right_window_inds에 저장
        # 픽셀의 인덱스는 nonzeroy와 nonzerox의 인덱스 값
        left_window_inds = ((nonzeroy >= win_y_low) & (nonzeroy <= win_y_high) & (nonzerox >= win_leftx_min) & (
                nonzerox <= win_leftx_max)).nonzero()[0]
        right_window_inds = ((nonzeroy >= win_y_low) & (nonzeroy <= win_y_high) & (nonzerox >= win_rightx_min) & (
                nonzerox <= win_rightx_max)).nonzero()[0]
        # print('right_window_inds :', right_window_inds)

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

    # 아무런 픽셀이 없는 윈도우가 7개 이하인것까지만 차선이 있다고 판단
    # left_lane_exist = 10 <= left_window_zero_count <= 20
    # right_lane_exist = right_window_zero_count <= 10

    # if intercept_count >= 5:
    # if avoid_car:
    #     left_lane_exist = True
    #     right_lane_exist = False
    # else:   
    #     left_lane_exist = False 
    #     right_lane_exist = True

    # if not left_lane_exist:
    #     start_leftX = None

    right_lane_exist = True
    left_lane_exist = False

    # 양쪽 차선이 모두 인식된 경우
    if left_lane_exist and right_lane_exist:
        print('Both Lane Detected')

        # 차선 픽셀의 x와 y좌표를 추출함
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

        output[lefty, leftx] = [255, 0, 0]  # 왼쪽 차선을 빨간색으로 표현
        output[righty, rightx] = [0, 0, 255]  # 오른쪽 차선을 파란색으로 표현

        # 각 차선의 픽셀 좌표에 대해 3차 다항식을 적합시켜 계수를 구함 - 3차 회귀식 구하기
        left_fit = np.polyfit(lefty, leftx, 3)  # 왼쪽 차선
        right_fit = np.polyfit(righty, rightx, 3)

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        left_plotx = np.polyval(left_fit, ploty) # 왼쪽 차선
        right_plotx = np.polyval(right_fit, ploty)  # 오른쪽 차선
        ploty = -(ploty - WARP_SIZE)

        left_lane_lidar_points = util.convert_point_bevcam2lidar(left_plotx, ploty)
        right_lane_lidar_points = util.convert_point_bevcam2lidar(right_plotx, ploty)

    # 왼쪽 차선만 인식된 경우
    elif left_lane_exist and not right_lane_exist:
        print('Only Left Lane Detected')

        try:
            # 차선 픽셀의 x와 y좌표를 추출함
            leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선

            output[lefty, leftx] = [255, 0, 0]  # 왼쪽 차선을 빨간색으로 표현

            # 각 차선의 픽셀 좌표에 대해 3차 다항식을 적합시켜 계수를 구함 - 3차 회귀식 구하기
            left_fit = np.polyfit(lefty, leftx, 3)  # 왼쪽 차선

            # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
            ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

            # 각 차선에 대한 플로팅 x값 계산
            # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
            left_plotx = np.polyval(left_fit, ploty)  # 왼쪽 차선
            ploty = -(ploty - WARP_SIZE)

            left_lane_lidar_points = util.convert_point_bevcam2lidar(left_plotx, ploty)
            right_lane_lidar_points = util.make_virtual_lane_simple('right', left_lane_lidar_points, LANE_WIDTH)
        except TypeError:
            return None

    # 오른쪽 차선만 인식된 경우
    elif not left_lane_exist and right_lane_exist:
        print('Only Right Lane Detected')

        try:
            # 차선 픽셀의 x와 y좌표를 추출함
            rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

            output[righty, rightx] = [0, 0, 255]  # 왼쪽 차선을 빨간색으로 표현

            right_fit = np.polyfit(righty, rightx, 3)

            # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
            ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

            # 각 차선에 대한 플로팅 x값 계산
            # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
            right_plotx = np.polyval(right_fit, ploty)  # 오른쪽 차선
            ploty = -(ploty - WARP_SIZE)

            right_lane_lidar_points = util.convert_point_bevcam2lidar(right_plotx, ploty)
            left_lane_lidar_points = util.make_virtual_lane_simple('left', right_lane_lidar_points, LANE_WIDTH)
        except TypeError:
            return

    else:
        print('양 쪽 차선 모두 인식 X')
        return None
    

    return left_lane_lidar_points, right_lane_lidar_points, output, start_rightX, start_leftX


def change_using_hsv(frame):
    # lower = np.array([0, 0, 138])
    # upper = np.array([179, 26, 255])
    lower = np.array([0, 0, 136])
    upper = np.array([179, 32, 255])











    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = cv2.inRange(frame, lower, upper)

    return result


    


# endregion 차선 찾기


if __name__ == '__main__':
    rospy.init_node('DetectLaneOpenCV', anonymous=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # Variables
    bridge = CvBridge()
    kmeans = KMeans(n_clusters=7, random_state=0, n_init=1)
    src, dst, M = util.get_camera_bev_parameters()
    previous_start_rightX = None
    previous_start_leftX = None
    avoid_car = False
    is_started = True

    # ROS Publisher
    lane_pub = rospy.Publisher('/lane_opencv', String, queue_size=1)

    # ROS Subscriber
    rospy.Subscriber('/avoid_car', Int8, callback_avoid_car)


    # ROS Subscriber
    th_h, th_l, th_s = (0, 255), (0, 255), (0,39)
    canny_low, canny_high = 200, 500


    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        lane_img = frame[int(CUT_ROAD_RATIO * IMAGE_HEIGHT):, :]  # 이미지의 하위 40%만 가져옴 (차선이 있는 부분)
        # lane_height, lane_width = lane_img.shape[:2]

        # HSL 연산 수행
        # img_gray = cv2.cvtColor(lane_img, cv2.COLOR_BGR2GRAY)
        # binary_img = hls_combine(lane_img, th_h, th_l, th_s)
        binary_img = change_using_hsv(lane_img)
        # binary_img = cv2.Canny(img_gray, canny_low, canny_high)
        # binary_img = combine_hsl_canny(binary_img, binary_img_canny)
        # binary_img = img_gray

        # binary_img = get_binary_image_clustering(kmeans, lane_img)

        warp_img, M, Minv = warp_image(binary_img, src, dst, (WARP_SIZE, WARP_SIZE))
        result = find_LR_lines(warp_img, previous_start_rightX, previous_start_leftX, is_started)

        if is_started:
            is_started = False

        if result is None:
            continue
        else:
            left_lane_lidar_points, right_lane_lidar_points, output, previous_start_rightX, previous_start_leftX = result

        left_lane_lidar_points.reverse()
        right_lane_lidar_points.reverse()

        print(right_lane_lidar_points[0])

        lane_result = [left_lane_lidar_points, right_lane_lidar_points]
        lane_result_str = json.dumps(lane_result)
        lane_pub.publish(lane_result_str)

        if args.vis:
            cv2.imshow('binary_img', binary_img)
            # cv2.imshow('warp_img', warp_img)
            cv2.imshow('output', output)
            # cv2.imshow('frame', frame)
            if cv2.waitKey(25) == ord('q'):
                break

