#!/usr/bin/env python
#-*- coding:utf-8 -*-

import rospy
from lane_detect.msg import lane_info_msg
#from lane_detect.msg import PathInfo
#from track.msg import PathInfo
from std_msgs.msg import Int32, Int8

import numpy as np
import time
import cv2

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

# region Line
class Line:
    def __init__(self):
        # 창의 폭 설정 (+/- margin)
        self.window_margin = 40
        # 지난 n 번의 반복에서 적합된 선의 x 값
        self.prevx = []
        # 가장 최근의 적합에 대한 다항식 계수
        self.current_fit = [np.array([False])]
        # 시작 x 값
        self.startx = None
        # 끝 x 값
        self.endx = None
        # 감지된 선 픽셀의 x 값
        self.allx = None
        # 감지된 선 픽셀의 y 값
        self.ally = None
        # 도로 정보
        self.road_inf = None  # 도로의 정보 (커브 방향)
        self.curvature = None  # 도로의 곡률 반지름
        self.deviation = None  # 도로에서 차의 위치 (편향 값)


# endregion Line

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
    warp_img[580:720, 230:480] = 0
    warp_img[630:720, 480:540] = 0

    #warp_img[360:720, 0:100] = 0
    #warp_img[360:720, 620:720] = 0


    return warp_img, M, Minv


# endregion 원근 변환

# region 차선 찾기

# 역할 : 원근 변환한 이미지를 받아 차선을 검출함
# 인자 : b_img - (edge 검출 연산한 이미지에 대해) 원근 변환한 이미지,
#        left_line - 왼쪽 차선 객체, right_line - 오른쪽 차선 객체
#       xm_per_pix : x 1픽셀 당 m 값, ym_per_pix : y 1픽셀 당 m 값
# 리턴 값 : 원근 변환한 이미지에서 차선을 표현한 이미지
def find_LR_lines(b_img, left_line, right_line, xm_per_pix, ym_per_pix, is_real):
    # 원근 변환한 이미지에 대해 세로방향 하위 절반 부분만 가지고 히스토그램을 계산함
    # 히스토그램은 각 열의 픽셀 합계 (세로방향 픽셀 합계)
    histogram = np.sum(b_img[int(b_img.shape[0] / 2):, :], axis=0)

    # 1차원 이미지를 3차원으로 쌓음
    output = np.dstack((b_img, b_img, b_img)) * 255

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

    window_margin = left_line.window_margin  # 윈도우의 마진 (window_margin*2가 윈도우의 세로 길이)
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

        # 원근 변환한 차선 이미지(3차원)에 현재 윈도우의 경계를 직사각형으로 그림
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

    # 아무런 픽셀이 없는 윈도우가 7개 이하인것까지만 차선이 있다고 판단
    left_lane_exist = left_window_zero_count <= 7
    right_lane_exist = right_window_zero_count <= 7

    # 양쪽 차선이 모두 인식된 경우
    if left_lane_exist and right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

        # 왼쪽 차선과 오른쪽 차선의 픽셀 값을 변경하여 차선 표현
        output[lefty, leftx] = [255, 0, 0]  # 왼쪽 차선을 빨간색으로 표현
        output[righty, rightx] = [0, 0, 255]  # 오른쪽 차선을 파란색으로 표현

        # 각 차선의 픽셀 좌표에 대해 2차 다항식을 적합시켜 계수를 구함 - 2차 회귀식 구하기
        try:
            left_fit = np.polyfit(lefty, leftx, 2)  # 왼쪽 차선
        except TypeError:
            left_fit = left_line.current_fit
        try:
            right_fit = np.polyfit(righty, rightx, 2)
        except TypeError:
            right_fit = right_line.current_fit

        # 현재 추정된 왼쪽 차선과 오른쪽 차선의 2차 다항식 계수를 각각 저장함
        left_line.current_fit = left_fit  # 왼쪽 차선
        right_line.current_fit = right_fit  # 오른쪽 차선

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        left_plotx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]  # 왼쪽 차선
        right_plotx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]  # 오른쪽 차선

        # 차선 평균 폭 계산
        avg_width = 0
        for i in range(0, 719, 20):
            current_width = abs(left_plotx[i] - right_plotx[i])
            avg_width += current_width
        avg_width /= 20
        print('avg_width :', avg_width)
        avg_width *= xm_per_pix

        if avg_width <= 0.5:
            print('차선 인식 이상!')
            return output, (False, False), None, None

        # 차선 좌표값을 각 이전 차선 정보 리스트에 추가
        left_line.prevx.append(left_plotx)  # 왼쪽 차선
        right_line.prevx.append(right_plotx)  # 오른쪽 차선

        # 이전 차선 정보가 5개가 넘는 경우 - 이전 차선 정보 일부를 이용하여 평균낸 값을 사용함
        # 이전 차선 정보가 5개 이하인 경우 - 현재 인식된 차선 정보를 그대로 사용함
        if len(left_line.prevx) > 5:  # 왼쪽 차선에 저장된 이전 차선 정보의 개수가 5개가 넘는 경우
            left_avg_line = smoothing(left_line.prevx, 5)
            left_avg_fit = np.polyfit(ploty, left_avg_line, 2)
            left_fit_plotx = left_avg_fit[0] * ploty ** 2 + left_avg_fit[1] * ploty + left_avg_fit[2]
            left_line.current_fit = left_avg_fit
            left_line.allx, left_line.ally = left_fit_plotx, ploty
        else:  # 왼쪽 차선에 저장된 이전 차선 정보의 개수가 10개 이하인 경우
            left_line.current_fit = left_fit
            left_line.allx, left_line.ally = left_plotx, ploty

        if len(right_line.prevx) > 5:  # 오른쪽 차선에 저장된 이전 차선 정보의 개수가 5개가 넘는 경우
            right_avg_line = smoothing(right_line.prevx, 5)
            right_avg_fit = np.polyfit(ploty, right_avg_line, 2)
            right_fit_plotx = right_avg_fit[0] * ploty ** 2 + right_avg_fit[1] * ploty + right_avg_fit[2]
            right_line.current_fit = right_avg_fit
            right_line.allx, right_line.ally = right_fit_plotx, ploty
        else:  # 오른쪽 차선에 저장된 이전 차선 정보의 개수가 10개 이하인 경우
            right_line.current_fit = right_fit
            right_line.allx, right_line.ally = right_plotx, ploty

        # 왼쪽과 오른쪽 차선의 시작 x값을 원근 변환한 이미지의 맨 아래의 x값으로 설정
        left_line.startx, right_line.startx = left_line.allx[len(left_line.allx) - 1], right_line.allx[
            len(right_line.allx) - 1]
        # 왼쪽과 오른쪽 차선의 끝 x값을 원근 변환한 이미지의 맨 위의 x값으로 설정
        left_line.endx, right_line.endx = left_line.allx[0], right_line.allx[0]

        # 차선의 각도 계산
        angle = calculate_angle(left_line, right_line, xm_per_pix, ym_per_pix, 'both', is_real)

        # 곡률 반지름 계산
        #curverad = rad_of_curvature(left_line, right_line, xm_per_pix, ym_per_pix, 'both', is_real)

    # 왼쪽 차선만 인식된 경우
    elif left_lane_exist and not right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        leftx, lefty = nonzerox[win_left_lane], nonzeroy[win_left_lane]  # 왼쪽 차선

        # 왼쪽 차선과 오른쪽 차선의 픽셀 값을 변경하여 차선 표현
        output[lefty, leftx] = [255, 0, 0]  # 왼쪽 차선을 빨간색으로 표현

        # 각 차선의 픽셀 좌표에 대해 2차 다항식을 적합시켜 계수를 구함 - 2차 회귀식 구하기
        try:
            left_fit = np.polyfit(lefty, leftx, 2)  # 왼쪽 차선
        except TypeError:
            left_fit = left_line.current_fit

        # 현재 추정된 왼쪽 차선과 오른쪽 차선의 2차 다항식 계수를 각각 저장함
        left_line.current_fit = left_fit  # 왼쪽 차선
        right_line.current_fit = np.array([False])

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        left_plotx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]  # 왼쪽 차선

        # 차선 좌표값을 각 이전 차선 정보 리스트에 추가
        left_line.prevx.append(left_plotx)  # 왼쪽 차선
        right_line.prevx.clear()

        # 이전 차선 정보가 10개가 넘는 경우 - 이전 차선 정보 일부를 이용하여 평균낸 값을 사용함
        # 이전 차선 정보가 10개 이하인 경우 - 현재 인식된 차선 정보를 그대로 사용함
        if len(left_line.prevx) > 5:  # 왼쪽 차선에 저장된 이전 차선 정보의 개수가 10개가 넘는 경우
            left_avg_line = smoothing(left_line.prevx, 5)
            left_avg_fit = np.polyfit(ploty, left_avg_line, 2)
            left_fit_plotx = left_avg_fit[0] * ploty ** 2 + left_avg_fit[1] * ploty + left_avg_fit[2]
            left_line.current_fit = left_avg_fit
            left_line.allx, left_line.ally = left_fit_plotx, ploty
        else:  # 왼쪽 차선에 저장된 이전 차선 정보의 개수가 10개 이하인 경우
            left_line.current_fit = left_fit
            left_line.allx, left_line.ally = left_plotx, ploty

        # 왼쪽과 오른쪽 차선의 시작 x값을 원근 변환한 이미지의 맨 아래의 x값으로 설정
        left_line.startx = left_line.allx[len(left_line.allx) - 1]
        # 왼쪽과 오른쪽 차선의 끝 x값을 원근 변환한 이미지의 맨 위의 x값으로 설정
        left_line.endx = left_line.allx[0]

        # 차선 경로 포인트 계산
        # 차선의 각도 계산
        angle = calculate_angle(left_line, None, xm_per_pix, ym_per_pix, 'left_only', is_real)
        avg_width = None
        # 곡률 반지름 계산
        #curverad = rad_of_curvature(left_line, None, xm_per_pix, ym_per_pix, 'left_only', is_real)

    # 오른쪽 차선만 인식된 경우
    elif not left_lane_exist and right_lane_exist:
        # 차선 픽셀의 x와 y좌표를 추출함
        rightx, righty = nonzerox[win_right_lane], nonzeroy[win_right_lane]  # 오른쪽 차선

        # 왼쪽 차선과 오른쪽 차선의 픽셀 값을 변경하여 차선 표현
        output[righty, rightx] = [0, 0, 255]  # 오른쪽 차선을 파란색으로 표현

        try:
            right_fit = np.polyfit(righty, rightx, 2)
        except TypeError:
            right_fit = right_line.current_fit

        # 현재 추정된 왼쪽 차선과 오른쪽 차선의 2차 다항식 계수를 각각 저장함
        right_line.current_fit = right_fit  # 오른쪽 차선
        left_line.current_fit = np.array([False])

        # 플로팅 x값을 계산하기 위한 배열 생성 (0 ~ 세로 길이 - 1 까지의 배열 (1간격))
        ploty = np.linspace(0, b_img.shape[0] - 1, b_img.shape[0])

        # 각 차선에 대한 플로팅 x값 계산
        # 이미지의 모든 y좌표에 대해서 각 y좌표에 대한 x좌표의 값 (차선에 대한)
        right_plotx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]  # 오른쪽 차선

        # 차선 좌표값을 각 이전 차선 정보 리스트에 추가
        right_line.prevx.append(right_plotx)  # 오른쪽 차선
        left_line.prevx.clear()

        if len(right_line.prevx) > 5:  # 오른쪽 차선에 저장된 이전 차선 정보의 개수가 10개가 넘는 경우
            right_avg_line = smoothing(right_line.prevx, 5)
            right_avg_fit = np.polyfit(ploty, right_avg_line, 2)
            right_fit_plotx = right_avg_fit[0] * ploty ** 2 + right_avg_fit[1] * ploty + right_avg_fit[2]
            right_line.current_fit = right_avg_fit
            right_line.allx, right_line.ally = right_fit_plotx, ploty
        else:  # 오른쪽 차선에 저장된 이전 차선 정보의 개수가 10개 이하인 경우
            right_line.current_fit = right_fit
            right_line.allx, right_line.ally = right_plotx, ploty

        # 왼쪽과 오른쪽 차선의 시작 x값을 원근 변환한 이미지의 맨 아래의 x값으로 설정
        right_line.startx = right_line.allx[len(right_line.allx) - 1]
        # 왼쪽과 오른쪽 차선의 끝 x값을 원근 변환한 이미지의 맨 위의 x값으로 설정
        right_line.endx = right_line.allx[0]

        # 차선 경로 포인트 계산
        # 차선의 각도 계산
        angle = calculate_angle(None, right_line, xm_per_pix, ym_per_pix, 'right_only', is_real)
        avg_width = None
        # 곡률 반지름 계산
        #curverad = rad_of_curvature(None, right_line, xm_per_pix, ym_per_pix, 'right_only', is_real)

    else:  # 양 쪽 차선이 모두 인식되지 않은 경우
        left_line.prevx.clear()
        right_line.prevx.clear()

        left_line.current_fit = np.array([False])

        angle = None
        avg_width = None

    return output, (left_lane_exist, right_lane_exist), angle, avg_width  # 원근 변환한 이미지에 왼쪽 차선과 오른쪽 차선을 각각 다른 색깔로 표시한 이미지


# 역할 : 가장 최근 pre_lines 개의 차선 정보의 평균값을 계산함
# 인자 : lines - 특정 차선의 모든 이전 차선 정보 (각 y좌표에 대한 차선 x좌표의 값),
#        pre_lines - 사용할 이전 차선 정보의 개수
# 리턴 값 : 최근 차선의 y좌표에 대한 x좌표의 평균값 (1차원 넘파이 배열)
def smoothing(lines, pre_lines=3):
    # 리스트(리스트 내에 넘파이 배열)를 넘파이 배열(넘파이 배열 내에 넘파이 배열)로 바꿈
    lines = np.squeeze(lines)
    # 720개(원근 변환한 이미지의 높이)의 0을 가진 넘파이 배열 생성
    avg_line = np.zeros((720))

    # 각 차선 정보에 대해서
    # reversed(lines)를 사용해서 가장 최근의 차선 정보부터
    for ii, line in enumerate(reversed(lines)):
        if ii == pre_lines:  # pre_lines 만큼의 차선 정보를 이용했으면
            break  # 빠져나가기
        avg_line += line  # 차선 정보 더하기
    avg_line = avg_line / pre_lines  # 차선의 평균 값

    return avg_line


def get_path_list(left_line, right_line, xm_per_pix, ym_per_pix, detect_status, is_real):
    ploty = np.linspace(0, 720-1, 720)
    path_y = np.linspace(0, 720-1, 20)  # y축 값

    if is_real:  # 실제 m값 좌표 기반
        if detect_status == 'both':
            leftx, rightx = left_line.allx, right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선
            rightx = rightx[::-1]  # 오른쪽 차선

            center_x = (leftx + rightx) / 2
            center_fit = np.polyfit(ploty, center_x, 2)

            path_x = center_fit[0]*(path_y**2) + center_fit[1]*path_y + center_fit[2]
            path_x -= 360

            path_x *= xm_per_pix
            path_y *= ym_per_pix
            path_x[0] = 0.0
            path_y[0] = 0.0

        elif detect_status == 'left_only':
            leftx = left_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선

            left_fit = np.polyfit(ploty, leftx, 2)
            path_x = left_fit[0]*(path_y**2) + left_fit[1]*path_y + left_fit[2]
            path_x -= 180

            path_x *= xm_per_pix
            path_y *= ym_per_pix
            path_x[0] = 0.0
            path_y[0] = 0.0

        elif detect_status == 'right_only':
            rightx = right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            rightx = rightx[::-1]  # 오른쪽 차선
            right_fit = np.polyfit(ploty, rightx, 2)

            path_x = right_fit[0] * (path_y ** 2) + right_fit[1] * path_y + right_fit[2]
            path_x -= 540

            path_x *= xm_per_pix
            path_y *= ym_per_pix
            path_x[0] = 0.0
            path_y[0] = 0.0

        return [path_x, path_y]




# 역할 : 현재 인식된 차선에 대한 각도를 계산함
# 인자 : left_line - 왼쪽 차선 Line 객체, right_line - 오른쪽 차선 Line 객체
# 리턴 값 : 없음
def calculate_angle(left_line, right_line, xm_per_pix, ym_per_pix, detect_status='both', is_real=False):
    # 차선을 2차 곡선에 적합한 값
    ploty = np.linspace(0, 720-1, 720)  # y축 값
    y = -40

    if is_real:  # 실제 m값 좌표 기반
        y *= ym_per_pix
        if detect_status == 'both':
            leftx, rightx = left_line.allx, right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선
            rightx = rightx[::-1]  # 오른쪽 차선

            center_x = (leftx + rightx) / 2
            center_fit = np.polyfit(ploty*ym_per_pix, center_x*xm_per_pix, 2)

            slope = 2 * center_fit[0] * y + center_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)
            # print('기울기 :', slope)
            # print('각도 : ', angle)

        elif detect_status == 'left_only':
            leftx = left_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선
            left_fit = np.polyfit(ploty*ym_per_pix, leftx*xm_per_pix, 2)

            slope = 2 * left_fit[0] * y + left_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)

            # print('기울기 :', slope)
            # print('각도 : ', angle)

        elif detect_status == 'right_only':
            rightx = right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            rightx = rightx[::-1]  # 오른쪽 차선
            right_fit = np.polyfit(ploty*ym_per_pix, rightx*xm_per_pix, 2)

            slope = 2 * right_fit[0] * y + right_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)

    else:  # 이미지 좌표 기반
        if detect_status == 'both':
            leftx, rightx = left_line.allx, right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선
            rightx = rightx[::-1]  # 오른쪽 차선

            center_x = (leftx + rightx) / 2
            center_fit = np.polyfit(ploty, center_x, 2)

            slope = 2 * center_fit[0] * y + center_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)
            # print('기울기 :', slope)
            # print('각도 : ', angle)

        elif detect_status == 'left_only':
            leftx = left_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            leftx = leftx[::-1]  # 왼쪽 차선
            left_fit = np.polyfit(ploty, leftx, 2)

            slope = 2 * left_fit[0] * y + left_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)
            # print('기울기 :', slope)
            # print('각도 : ', angle)

        elif detect_status == 'right_only':
            rightx = right_line.allx  # x축 값

            # 왼쪽과 오른쪽 차선 x축 값을 역순으로 하여 저장
            rightx = rightx[::-1]  # 오른쪽 차선
            right_fit = np.polyfit(ploty, rightx, 2)

            slope = 2 * right_fit[0] * y + right_fit[1]
            radian = np.arctan(slope)
            angle = radian * (180 / np.pi)
        # print('기울기 :', slope)
        # print('각도 : ', angle)

    #print('각도 :', angle)

    return angle





# endregion 차선 찾기

# region 차선 그리기

# main에서 호출하는 함수
# 역할 :
# 인자 : img - 원근 변환한 이미지에서 차선을 표현한 이미지,
#        left_line - 왼쪽 차선 Line 객체, right_line - 오른쪽 차선 Line 객체
#        lane_color - 차선의 색깔, road_color - 도로의 색깔
# 리턴 값 : result - 원근 변환한 이미지에 차선 부분을 표현한 이미지,
#           window_img - 검정색 이미지에 차선 부분을 표현한 이미지
def draw_lane(img, left_line, right_line, lane_exist, lane_color=(255, 0, 255), road_color=(0, 255, 0)):
    left_lane_exist = lane_exist[0]
    right_lane_exist = lane_exist[1]

    # img와 동일한 형태의, 0으로 채워진 넘파이 배열 (검정색으로 채워진 이미지)
    window_img = np.zeros_like(img)

    # 왼쪽 차선과 오른쪽 차선의 정보
    window_margin = left_line.window_margin  # 윈도우의 마진
    if left_lane_exist:
        left_plotx = left_line.allx
    if right_lane_exist:
        right_plotx = right_line.allx
    ploty = left_line.ally  # 차선의 y값

    # 왼쪽 차선의 왼쪽 부분과 오른쪽 부분의 x좌표
    if left_lane_exist:
        left_pts_l = np.array([np.transpose(np.vstack([left_plotx - window_margin / 5, ploty]))])  # 왼쪽
        left_pts_r = np.array([np.flipud(np.transpose(np.vstack([left_plotx + window_margin / 5, ploty])))])  # 오른쪽
        left_pts = np.hstack((left_pts_l, left_pts_r))

    # 오른쪽 차선의 왼쪽 부분과 오른쪽 부분의 x좌표
    if right_lane_exist:
        right_pts_l = np.array([np.transpose(np.vstack([right_plotx - window_margin / 5, ploty]))])  # 왼쪽
        right_pts_r = np.array([np.flipud(np.transpose(np.vstack([right_plotx + window_margin / 5, ploty])))])  # 오른쪽
        right_pts = np.hstack((right_pts_l, right_pts_r))

    # 검정색 이미지에 차선 부분을 lane_color에 저장된 색깔로 채움
    if left_lane_exist:
        cv2.fillPoly(window_img, np.int_([left_pts]), lane_color)
    if right_lane_exist:
        cv2.fillPoly(window_img, np.int_([right_pts]), lane_color)

    # 차선 내부 도로 부분의 왼쪽 부분과 오른쪽 부분의 x좌표
    if left_lane_exist:
        pts_left = np.array([np.transpose(np.vstack([left_plotx + window_margin / 5, ploty]))])
    if right_lane_exist:
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_plotx - window_margin / 5, ploty])))])

    if left_lane_exist and right_lane_exist:  # 양쪽 차선 모두 인식된 경우
        pts = np.hstack((pts_left, pts_right))

        # 검정색 이미지에 도로 부분을 road_color에 저장된 색깔로 채움
        cv2.fillPoly(window_img, np.int_([pts]), road_color)

    # 원근 변환한 이미지에 차선 부분을 표현한 이미지를 더해서 하나의 이미지로 결합함
    result = cv2.addWeighted(img, 1, window_img, 0.3, 0)

    return result, window_img


# endregion 차선 그리기


# endregion finding_lines

# region main

def main():
    #### 직접 조정해야 하는 값  ############################################
    th_h, th_l, th_s = (0, 255), (0, 220), (0, 255)
    canny_low, canny_high = 465, 800  # canny threshold 값
    cut_ratio = 0.4  # 도로 부분만 자를 비율

    # 원근 변환 (Perspective Transform) 좌표
    src = np.float32([[435, 170], [242, 429], [794, 170], [977, 429]])
    dst = np.float32([[200, 0], [200, 720], [520, 0], [520, 720]])

    # 원근 변환 이미지의 1픽셀 당 m 거리 값
    xm_per_pix = 1.5 / 320
    ym_per_pix = 1.5 / 720

    # 실제 m값 좌표를 기반으로 할 지 여부
    is_real = True
    # cv2.imshow()로 보여줄지 여부
    is_visualization = True
    ##################################################################

    # ros 설정
    rospy.init_node('lane_detection', anonymous=True)
    rospy.Subscriber("/section", Int32, callback_section)
    degree_pub = rospy.Publisher('/lane_chatter', lane_info_msg, queue_size=1)
    change_lane_pub = rospy.Publisher('/change_lane', Int8, queue_size=1)
    degree_msg = lane_info_msg()
    section = None

    # 왼쪽과 오른쪽 차선 객체 생성
    left_line = Line()
    right_line = Line()

    # 카메라 번호 기본
    # 15인치 노트북 : 2
    # 17인치 노트북 : 4
    cap = cv2.VideoCapture(4, cv2.CAP_V4L2)

    # 카메라 해상도 1280x720으로 설정
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 초기 차선 픽셀 값 설정
    max_value = None

    current_state = 'Not Lane'  # 'Lane'과 'Not Lane'
    is_publish = False
    to_lane_time = None  # 차선X -> 차선O 로 넘어가는 시간 체크
    to_not_lane_time = None  # 차선O -> 차선X 로 넘어가는 시간 체크

    '''start_time = time.time()
    while cap.isOpened():
        if time.time() - start_time >= 10:
            break
        else:'''


    while cap.isOpened():  # 비디오의 한 프레임마다

        _, img = cap.read()
        height, width = img.shape[:2]  # 이미지의 높이와 너비
        lane_img = img[int(cut_ratio * height):, :]  # 이미지의 하위 40%만 가져옴 (차선이 있는 부분)
        lane_height, lane_width = lane_img.shape[:2]

        # HSL 연산 수행
        img_gray = cv2.cvtColor(lane_img, cv2.COLOR_BGR2GRAY)
        if max_value is None:
            max_value = np.max(img_gray)
        img_gray[(img_gray>int(max_value*0.85)) & (img_gray<int(max_value*1.15))] = 255
        img_gray[(img_gray<=int(max_value*0.85)) | (img_gray>=int(max_value*1.15))] = 0
        #binary_img_canny = hls_combine(lane_img, th_h, th_l, th_s)
        #binary_img = cv2.Canny(lane_img, canny_low, canny_high)
        #binary_img = combine_hsl_canny(img_gray, binary_img_canny)
        binary_img = img_gray

        # 원근 변환한 이미지와 원근 변환 행렬, 역원근 변환 행렬 계산
        warp_img, M, Minv = warp_image(binary_img, src, dst, (720, 720))
        # 차선 계산
        searching_img, lane_exist, angle, avg_width = find_LR_lines(warp_img, left_line, right_line, xm_per_pix, ym_per_pix, is_real)

        if lane_exist[0] and lane_exist[1]:  # 차선이 인식된 경우
            if current_state == 'Not Lane':
                if to_lane_time is None:
                    to_lane_time = time.time()
                    is_publish = False
                    #print(1)
                else:
                    time_passed = time.time() - to_lane_time
                    if time_passed < 1:
                        is_publish = False
                        #print(2)
                    else:
                        is_publish = True
                        to_lane_time = None
                        current_state = 'Lane'
                        # 차선 인식됨 넘겨주기
                        print('\n\n차선 시작!!!!!\n\n')
                        change_lane_pub.publish(1)

            elif current_state == 'Lane':
                is_publish = True
                #print(3)

            if avg_width <= 0.3:
                is_publish = False
                to_lane_time = None

            
        elif lane_exist[0] or lane_exist[1]:
            if current_state == 'Not Lane':
                is_publish = False
            elif current_state == 'Lane':
                is_publish = True
        elif not lane_exist[0] and not lane_exist[1]:  # 차선이 인식되지 않은 경우
            if current_state == 'Not Lane':
                is_publish = False
                #print(4)
            elif current_state == 'Lane':  # 직선 조향
                path = list()
                path.append(np.linspace(0, 1, 20))
                path.append([0.0] * 20)
                if to_not_lane_time is None:
                    to_not_lane_time = time.time()
                    is_publish = True
                    #print(5)
                else:
                    time_passed = time.time() - to_not_lane_time
                    if time_passed < 1:
                        is_publish = True
                        #print(6)
                    else:
                        to_not_lane_time = None
                        current_state = 'Not Lane'
                        is_publish = False
                        # 차선 끊김 넘겨주기
                        print('\n\n차선 끝!!!!!\n\n')
                        change_lane_pub.publish(0)

        if angle is not None and is_publish:
            print('publish degree :', angle)
            degree_msg.angle = angle
            degree_pub.publish(degree_msg)

        try:
            if is_visualization:
                # 원근 변환한 이미지에 차선 부분을 표현한 이미지 계산
                w_comb_result, w_color_result = draw_lane(searching_img, left_line, right_line, lane_exist)

                # 검정색 바탕에 차선 부분만 표현한 이미지를 역원근 변환
                color_result = cv2.warpPerspective(w_color_result, Minv, (width, lane_height))
                lane_color = np.zeros_like(img)  # 전체 이미지와 동일한 형태의 0으로 채워진 넘파이 배열 (검정색 이미지)
                # 전체 이미지와 동일한 형태의 검정색 이미지에 차선 부분만 표현
                lane_color[int(cut_ratio * height):int(cut_ratio * height) + color_result.shape[0], :] = color_result

                # 현재 이미지에 차선 부분 표현을 더함
                result = cv2.addWeighted(img, 1, lane_color, 0.6, 0)

                cv2.imshow('result', result)
                cv2.imshow('test', w_comb_result)
                # cv2.imshow('warp_img', warp_img)
                # cv2.imshow('w_comb_result', searching_img)
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    cv2.destroyAllWindows()
                    break
        except:
            print('visualization 오류 발생!!')


# endregion main

if __name__ == '__main__':
    print('lane_detection started!!')
    try:
        main()
    except rospy.ROSInterruptException:
        pass