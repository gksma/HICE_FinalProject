#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import PoseStamped
from ublox_msgs.msg import NavPVT

import threading
import requests
import socket
import struct
import time
import json
import cv2
import utm

ZONE_NUMBER = 52
ZONE_LETTER = 'S'

SERVER_IP = '3.38.247.220'
SERVER_PORT = 5100

def upload_speed():
    global speed

    while not rospy.is_shutdown():
        # print('speed :', speed)

        data = {'value': speed}
        headers = {'Content-Type':'application/json'}
        response = requests.post(speed_url, data=json.dumps(data), headers=headers)

        time.sleep(0.1)

def navpvt_callback(msg):
    global speed
    speed = msg.gSpeed * 0.0036  # mm/s 단위를 km/h로 변환

def utm_callback(msg):
    coord_x = msg.pose.position.x
    coord_y = msg.pose.position.y
    lat, lng = utm.to_latlon(coord_x, coord_y, ZONE_NUMBER, ZONE_LETTER)
    print('lat : {}, lng : {}'.format(lat, lng))

    data = {'lat': lat, 'lng': lng}
    headers = {'Content-Type':'application/json'}
    response = requests.post(latlng_url, data=json.dumps(data), headers=headers)

if __name__ == '__main__':
    rospy.init_node('upload_gps', anonymous=True)

    rospy.Subscriber('utm', PoseStamped, utm_callback)
    rospy.Subscriber("/ublox_position_receiver/navpvt", NavPVT, navpvt_callback)

    speed = 0

    speed_url = 'http://{}:{}/upload_speed'.format(SERVER_IP, SERVER_PORT)
    latlng_url = 'http://{}:{}/upload_latlng'.format(SERVER_IP, SERVER_PORT)

    threading.Thread(target=upload_speed).start()

    rospy.spin()

    