#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import String

from paddleocr import PaddleOCR
import numpy as np
import argparse
import json
import time
import cv2

import logging
logging.disable(logging.DEBUG)
logging.disable(logging.WARNING)

if __name__ == '__main__':
    rospy.init_node('ParkingCrackdownOCR', anonymous=True)
    
    ocr = PaddleOCR(use_angle_cls=True, lang='korean', det_db_unclip_ratio=1.6, det_db_box_thresh=0.3)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # ROS Publisher
    ocr_pub = rospy.Publisher('/parking_ocr', String, queue_size=1)
    
    bridge = CvBridge()
    print('Start!!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message("/usb_cam2/image_raw", Image)
        frame = bridge.imgmsg_to_cv2(image_msg, "bgr8")

        result = ocr.ocr(frame, cls=True)
        result_list = list()

        if result is not None and result[0] is not None and  len(result[0]) > 0:
            for line in result[0]:
                box = line[0]
                text = line[1][0].replace(' ', '').strip()
                score = line[1][1]
                center = ((box[0][0]+box[1][0])/2, (box[0][1]+box[2][1])/2)

                if score >= 0.9:
                    result_list.append({'center':center, 'text':text, 'score':score})

                # print(box, text, score)
                
                if args.vis:
                    box = np.array(box).astype(np.int32)
                    cv2.polylines(frame, [box], isClosed=True, color=(0, 255, 0), thickness=2)

                    text_position = (box[0][0], box[0][1] - 10)
                    cv2.putText(frame, f'{text}', text_position,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)


        publish_str = json.dumps(result_list,)
        ocr_pub.publish(publish_str)
        print(publish_str)

        if args.vis:
            cv2.imshow('frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


        
