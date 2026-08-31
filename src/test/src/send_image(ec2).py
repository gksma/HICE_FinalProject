import socket
import cv2
import struct

SERVER_IP = '0.0.0.0'
SERVER_PORT = 5000

# 소켓 생성 및 바인딩
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((SERVER_IP, SERVER_PORT))
server_socket.listen(1)

print('서버가 시작되었습니다. 연결 대기 중...')

conn, addr = server_socket.accept()
print(f'클라이언트 {addr} 연결됨')

while True:
    frame = cv2.imread('latest_image.jpg')
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # if not frame:
    #     break

    # 이미지 인코딩 (JPEG 형식)
    _, img_encoded = cv2.imencode('.jpg', frame)

    # 이미지 크기를 먼저 전송 (4바이트 정수)
    img_size = len(img_encoded)
    conn.sendall(struct.pack(">L", img_size))

    # 이미지 데이터 전송
    conn.sendall(img_encoded.tobytes())

cap.release()
conn.close()
server_socket.close()