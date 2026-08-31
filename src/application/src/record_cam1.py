#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from datetime import datetime
import threading
import requests
import struct
import time
import cv2
import shutil
import os

SERVER_IP = '3.38.247.220'
SERVER_PORT = 5300

def get_is_record():
    global is_record

    while not rospy.is_shutdown():
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                if data['is_record'] and data['record_cam1']:
                    is_record = True
                else:
                    is_record = False

            else:
                print('Error: Received Status code', response.status_code)

        except requests.RequestException as e:
            print('Error :', e)
        
        time.sleep(1)

def make_video(record_time):
    images = os.listdir(image_save_dir)
    images.sort()
    
    video_fps = int(len(images) / record_time)

    current_time = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    video_name = '/home/siewoo/catkin_ws/src/application/src/.video/{}_cam1.mp4'.format(current_time)
    video = cv2.VideoWriter(video_name, cv2.VideoWriter_fourcc(*'DIVX'), video_fps, (1280, 720))

    for image in images:
        video.write(cv2.imread(os.path.join(image_save_dir, image)))

    cv2.destroyAllWindows()
    video.release()

    with open(video_name, 'rb') as file:
        files = {'file': file}
        response = requests.post(video_upload_url, files=files)

    os.remove(video_name)

    print('저장 완료!')

    

if __name__ == '__main__':
    rospy.init_node('record_cam1', anonymous=True)

    url = 'http://{}:{}/get_is_record_cam1'.format(SERVER_IP, SERVER_PORT)
    video_upload_url = 'http://{}:{}/upload_video_cam1'.format(SERVER_IP, SERVER_PORT)

    image_save_dir = '/home/siewoo/catkin_ws/src/application/src/.cam1'
    record_start_time = None
    is_record = False
    save_idx = 0

    threading.Thread(target=get_is_record).start()

    bridge = CvBridge()
    while not rospy.is_shutdown():
        if record_start_time is not None and not is_record:  # 녹화 중지
            print('녹화 중지!!')
            record_time = time.time() - record_start_time
            record_start_time = None
            make_video(record_time)

        if not is_record:
            time.sleep(1)
            continue

        if record_start_time is None:  # 녹화 시작
            print('녹화 시작!!')
            if os.path.exists(image_save_dir):
                shutil.rmtree(image_save_dir)
            os.mkdir(image_save_dir)

            record_start_time = time.time()
            save_idx = 0



        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        frame = cv2.putText(frame, current_time, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (255,255,255))
        frame = cv2.putText(frame, 'Cam1', (20, 75), cv2.FONT_HERSHEY_DUPLEX, 1, (255,255,255))


        cv2.imwrite('{}/{:08d}.jpg'.format(image_save_dir, save_idx), frame)
        save_idx += 1

        