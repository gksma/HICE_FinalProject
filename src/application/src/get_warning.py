#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy

import threading
import requests
import socket
import struct
import time
import json
import cv2
import os

from gtts import gTTS
import playsound

SERVER_IP = '3.38.247.220'
SERVER_PORT = 5200

def speak_warning(text):
    tts = gTTS(text=text, lang='ko')
    filename = '/home/siewoo/catkin_ws/src/application/src/.sound/voice.mp3'
    tts.save(filename)
    playsound.playsound(filename)
    os.remove(filename)

if __name__ == '__main__':
    rospy.init_node('get_warning', anonymous=True)

    url = 'http://{}:{}/get_warning'.format(SERVER_IP, SERVER_PORT)
    
    while not rospy.is_shutdown():
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                print(data['warning_message'])
                
                speak_warning(data['warning_message'])
            else:
                print('Error: Received Status code', response.status_code)

        except requests.RequestException as e:
            print('Error :', e)

        time.sleep(1)

    