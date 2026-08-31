from datetime import datetime
import socket
import struct
import os

UPLOAD_FOLDER = '/home/ubuntu/send_image'
latest_image_path = None

print('접속 대기중...')

server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(('0.0.0.0', 5000))
server_socket.listen(1)

client_socket, addr = server_socket.accept()
print(str(addr),'에서 접속이 확인되었습니다.')

while True:
    # Receive Image Size
    data = client_socket.recv(4)
    img_size = struct.unpack(">L", data)[0]

    # Receive Image
    img_data = b""
    while len(img_data) < img_size:
        packet = client_socket.recv(img_size - len(img_data))
        if not packet:
            break
        img_data += packet

    # 파일 저장 경로 설정 및 저장
    latest_image_path = os.path.join(UPLOAD_FOLDER, 'latest_image.jpg')
    with open(latest_image_path, 'wb') as f:
        f.write(img_data)

    current_datetime = datetime.now()
    formatted_datetime = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
    print(f"이미지 저장 완료 :", formatted_datetime)
