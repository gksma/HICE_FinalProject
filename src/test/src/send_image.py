xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxZXxzzzzzzxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxzZZZZ
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import requests
import socket
import struct
import cv2

SERVER_IP = '13.125.114.106'
SERVER_PORT = 5000

if __name__ == '__main__':
    rospy.init_node('send_image', anonymous=True)

    # client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # client_socket.connect((SERVER_IP, SERVER_PORT))
    url = 'http://13.125.114.106:5000/upload'
    # print('접속 완료')

    bridge = CvBridge()
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
        frame = cv2.resize(frame, (640, 360))

        _, img_encoded = cv2.imencode('.jpg', frame)
        byte_im = img_encoded.tobytes()

        # EC2 서버로 이미지 전송
        files = {'file': ('image.jpg', byte_im, 'image/jpeg')}
        response = requests.post(url, files=files)
        
        #print(response.text)

        # img_size = len(img_encoded)

        # client_socket.sendall(struct.pack(">L", img_size))
        # client_socket.sendall(img_encoded.tobytes())

        # # 0.1초 대기 (100ms)
        # time.sleep(0.1)

        #frame = cv2.resize(frame, (640, 360))
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) == ord('q'):
            break