#!/usr/bin/env python
#-*- coding:utf-8 -*-

import rospy
from std_msgs.msg import Int32, Int8, Float32
from visualization_msgs.msg import MarkerArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from sklearn.cluster import KMeans
from pathlib import Path
import numpy as np
import time
import cv2

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE, XM_PER_PIXEL, YM_PER_PIXEL, CAR_OFFSET

LANE_WIDTH = 1.5

# Callback Functions

def callback_section(msg):
    global section
    section = msg.data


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
    flag = (img_gray!=0)&(binary_img_canny!=0)
    res = np.zeros_like(img_gray)
    #binary_img = (binary_img_hls + binary_img_canny)/2
    #binary_img[binary_img != 0] = 255
    res[flag] = 255

    return res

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
def find_LR_lines(b_img):
    # 원근 변환한 이미지에 대해 세로방향 하위 절반 부분만 가지고 히스토그램을 계산함
    # 히스토그램은 각 열의 픽셀 합계 (세로방향 픽셀 합계)
    histogram = np.sum(b_img[int(b_img.shape[0] / 2):, :], axis=0)

    # 왼쪽 차선과 오른쪽 차선의 시작 x 좌표값 구하기
    midpoint = np.int32(histogram.shape[0] / 2)  # 히스토그램의 중간 부분 (이미지의 가로 방향)
    start_leftX = np.argmax(histogram[:midpoint])  # 왼쪽 부분에서 픽셀 값이 가장 많은 열을 왼쪽 차선의 시작 x값으로 설정
    start_rightX = np.argmax(histogram[midpoint:]) + midpoint  # 오른쪽 부분에서 픽세 값이 가장 많은 열을 오른쪽 차선의 시작 x값으로 설정

    num_windows = 10  # 슬라이딩 윈도우의 개수
    window_height = np.int32(b_img.shape[0] / num_windows)  # 슬라이딩 윈도우의 높이

    # 흑백 이미지 (채널=1)에서 0이 아닌 픽셀의 좌표를 찾음
    nonzero = b_img.nonzero()  # 0이 아닌 좌표값들의 리스트
    nonzeroy = np.array(nonzero[0])  # 0이 아닌 좌표값들의 y 좌표 리스트
    nonzerox = np.array(nonzero[1])  # 0이 아닌 좌표값들의 x 좌표 리스트

    # 왼쪽 차선과 오른쪽 차선의 현재 x 좌표를 시작 x 좌표로 설정
    current_leftX = start_leftX
    current_rightX = start_rightX

    # 윈도우 중심의 x좌표를 옮기기 위한 최소한의 차선 픽셀 수
    min_num_pixel = 50

    # 각 윈도우에서 찾은 차선 픽셀의 인덱스를 저장할 리스트 선언 및 초기화
    win_left_lane = []
    win_right_lane = []

    # 각 윈도우에 있는 픽셀 개수 리스트
    left_lane_pixel_num_list = list()
    right_lane_pixel_num_list = list()

    window_margin = 40  # 윈도우의 마진 (window_margin*2가 윈도우의 세로 길이)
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

    # 아무런 픽셀이 없는 윈도우가 7개 이하인것까지만 차선이 있다고 판단
    left_lane_exist = left_window_zero_count <= 7
    right_lane_exist = right_window_zero_count <= 7

    # 양쪽 차선이 모두 인식된 경우
    if left_lane_exist and right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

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

        # 차선의 각도 계산
        angle, waypoint_lidar = calculate_angle(left_lane_lidar_points, right_lane_lidar_points)

    # 왼쪽 차선만 인식된 경우
    elif left_lane_exist and not right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선

        # 각 차선의 픽셀 좌표에 대해 3차 다항식을 적합시켜 계수를 구함 - 3차 회귀식 구하기
        left_fit = np.polyfit(lefty, leftx, 3)  # 왼쪽 차선

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        left_plotx = np.polyval(left_fit, ploty)  # 왼쪽 차선
        ploty = -(ploty - WARP_SIZE)

        left_lane_lidar_points = util.convert_point_bevcam2lidar(left_plotx, ploty)
        right_lane_lidar_points = util.make_virtual_lane('right', left_lane_lidar_points, LANE_WIDTH)

        # 차선의 각도 계산
        angle, waypoint_lidar = calculate_angle(left_lane_lidar_points, right_lane_lidar_points)

    # 오른쪽 차선만 인식된 경우
    elif not left_lane_exist and right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

        right_fit = np.polyfit(righty, rightx, 3)

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        right_plotx = np.polyval(right_fit, ploty)  # 오른쪽 차선
        ploty = -(ploty - WARP_SIZE)

        right_lane_lidar_points = util.convert_point_bevcam2lidar(right_plotx, ploty)
        left_lane_lidar_points = util.make_virtual_lane('left', right_lane_lidar_points, LANE_WIDTH)

        # 차선의 각도 계산
        angle, waypoint_lidar = calculate_angle(left_lane_lidar_points, right_lane_lidar_points)

    else:
        print('양 쪽 차선 모두 인식 X')

    return angle, left_lane_lidar_points, right_lane_lidar_points, waypoint_lidar


# Pure Pursuit 알고리즘을 사용한 조향각 계산
def calculate_angle(left_lane_lidar_points, right_lane_lidar_points):
    plotx = np.array([pt[0] for pt in left_lane_lidar_points])

    lefty = np.array([pt[1] for pt in left_lane_lidar_points])
    righty = np.array([pt[1] for pt in right_lane_lidar_points])
    mid_idx = util.calculate_m2idx(4, plotx)

    """ 2024-07-19 차선 중간 경로 포인트 생성 """
    waypoint_temp = []
    mid_center_x = plotx[mid_idx]
    mid_center_y = (lefty[mid_idx] + righty[mid_idx]) / 2
    start_x = CAR_OFFSET
    start_y = 0
    temp_fit = np.polyfit([start_x, mid_center_x], [start_y, mid_center_y], 1)
    for i in range(len(lefty)):
        if i < mid_idx:
            mid_y = temp_fit[0]*plotx[i] + temp_fit[1]
        else:
            mid_y = (lefty[i] + righty[i]) / 2
        mid_x = plotx[i]
        waypoint_temp.append((mid_x, mid_y))
    """ 차선 중간 경로 포인트 생성 끝 """

    waypoint_x = list()
    waypoint_y = list()
    for pt in waypoint_temp:
        waypoint_x.append(pt[0])
        waypoint_y.append(pt[1])
    waypoint_fit = np.polyfit(waypoint_x, waypoint_y, 3)
    waypoint_ploty = np.polyval(waypoint_fit, plotx)

    waypoint = list()
    for i in range(len(plotx)):
        waypoint.append((plotx[i], waypoint_ploty[i]))

    L = 1.04
    ''' 화면상에서 차량의 위치 (아마 카메라가 달린 위치로 계속 고정되지 않을까 싶습니다...) '''
    car_location_x, car_location_y = 0, 0
    
    ''' Ld에 해당하는 mid_points[] 내의 점 인덱스 '''
    target_index = 719

    ''' Ld에 해당하는 mid_points[] 내의 점과 차량과의 실제 거리 (화면이 실제와 몇대몇 비율인지 알아야 할거 같음) '''
    distance = 2.5

    dx = waypoint[target_index][0] - car_location_x
    dy = waypoint[target_index][1] - car_location_y
    temp_alpha = np.arctan2(dy, dx)

    radian = np.arctan(2 * L * np.sin(temp_alpha) / (distance))
    angle = radian*(180/np.pi)
    """ 차선 중간 경로 포인트 pure_pursuit 끝 """

    return angle, waypoint


def get_binary_image_clustering(kmeans, frame):
    pixels = frame.reshape((-1, 3))

    kmeans.fit(pixels)
    centers = kmeans.cluster_centers_
    white_cluster = np.argmax(np.sum(centers, axis=1))

    binary_image = np.where(kmeans.labels_ == white_cluster, 255, 0)
    binary_image = binary_image.reshape(frame.shape[:2]).astype(np.uint8)

    return binary_image


# endregion 차선 찾기

# endregion finding_lines

# region main

def main():
    rospy.init_node('lane_opencv', anonymous=True)

    # ROS Publisher
    lane_vis_pub = rospy.Publisher("/lane_vis_pub", MarkerArray, queue_size=1)
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    angle_pub = rospy.Publisher('/visionDeg', Float32, queue_size=1)

    # ROS Subscriber
    rospy.Subscriber("/section", Int32, callback_section)

    bridge = CvBridge()
    kmeans = KMeans(n_clusters=3, random_state=0)

    src, dst, M = util.get_camera_bev_parameters()
    th_h, th_l, th_s = (130, 255), (0, 255), (0, 0)
    section = 1

    while not rospy.is_shutdown():
        if section != 1:
            time.sleep(0.1)
            continue

        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        img = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        lane_img = img[int(CUT_ROAD_RATIO * IMAGE_HEIGHT):, :]  # 이미지의 하위 40%만 가져옴 (차선이 있는 부분)
        lane_height, lane_width = lane_img.shape[:2]

        # HSL 연산 수행
        # img_gray = cv2.cvtColor(lane_img, cv2.COLOR_BGR2GRAY)
        # binary_img = hls_combine(lane_img, th_h, th_l, th_s)
        # binary_img = cv2.Canny(lane_img, canny_low, canny_high)
        # binary_img = combine_hsl_canny(img_gray, binary_img_canny)
        # binary_img = img_gray

        binary_img = get_binary_image_clustering(kmeans, img)

        # 원근 변환한 이미지와 원근 변환 행렬, 역원근 변환 행렬 계산
        warp_img, M, Minv = warp_image(binary_img, src, dst, (WARP_SIZE, WARP_SIZE))
        # 차선 계산
        angle, left_lane_lidar_points, right_lane_lidar_points, waypoint_lidar = find_LR_lines(warp_img)
        print('angle :', angle)

        angle_pub.publish(angle)

        # Waypoint Visualization
        waypoint_vis_pt = [pt for i, pt in enumerate(waypoint_lidar) if i%10 == 0]
        ob = util.visualization_marker_array(waypoint_vis_pt, (0,255,0), 0.1, 0.1, 0.1)
        waypoint_vis_pub.publish(ob)

        # Lane Visualization
        lane_vis_points = [pt for i, pt in enumerate(left_lane_lidar_points + right_lane_lidar_points) if i%10 == 0]
        ob = util.visualization_marker_array(lane_vis_points, (255,255,255), 0.1, 0.1, 0.1)
        lane_vis_pub.publish(ob)

        




# endregion main

if __name__ == '__main__':
    print('lane_detection started!!')
    try:
        main()
    except rospy.ROSInterruptException:
        pass