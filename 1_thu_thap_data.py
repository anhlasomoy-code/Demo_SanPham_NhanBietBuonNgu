import cv2
import mediapipe as mp
import csv
import numpy as np
from scipy.spatial import distance
from datetime import datetime
import os

# ==================== CẤU HÌNH ====================
OUTPUT_FILENAME = 'driver_ear_data.csv'
# Chỉ số mắt chính xác hơn (refine landmarks)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]  # Mắt trái
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]  # Mắt phải
NOSE_TIP_IDX = 1
CHIN_IDX = 152  # Thêm điểm cằm để phát hiện quay đầu tốt hơn

def calculate_ear(eye_landmarks):
    """Tính Eye Aspect Ratio"""
    if len(eye_landmarks) < 6:
        return 0.0
    # Khoảng cách dọc (chiều cao mắt)
    A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
    # Khoảng cách ngang (chiều rộng mắt)
    C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def get_face_direction(nose_x, chin_x):
    """Tính hướng mặt dựa vào nose và chin"""
    diff = nose_x - chin_x
    if diff > 0.05:
        return 3  # Quay trái
    elif diff < -0.05:
        return 4  # Quay phải
    else:
        return 0  # Thẳng

# Khởi tạo camera
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Tạo file CSV mới hoặc ghi tiếp
file_exists = os.path.isfile(OUTPUT_FILENAME)

with open(OUTPUT_FILENAME, mode='a' if file_exists else 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    
    # Ghi header nếu file mới
    if not file_exists:
        writer.writerow(['left_ear', 'right_ear', 'nose_x', 'nose_y', 'chin_x', 'chin_y', 'label', 'timestamp'])
    
    print("=" * 60)
    print("=== HUMG DMS: THU THẬP DỮ LIỆU NÂNG CAO ===")
    print("=" * 60)
    print("HƯỚNG DẪN:")
    print("  - Nhìn thẳng, nháy mắt bình thường → Nhấn phím 0")
    print("  - Quay đầu SANG TRÁI → Nhấn phím 3")
    print("  - Quay đầu SANG PHẢI → Nhấn phím 4")
    print("  - NHẮM MẮT (chớp mắt chậm) → Nhấn phím 1")
    print("  - ESC: Thoát và lưu file")
    print("=" * 60)
    print("\n⚠️ LƯU Ý: Hệ thống sẽ hiển thị giá trị EAR để bạn canh chỉnh")
    print("   EAR > 0.25: Mắt mở bình thường")
    print("   EAR < 0.20: Mắt đang nhắm\n")
    
    frame_count = 0
    ear_history = []
    
    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # QUAN TRỌNG: Bật để detect mắt chính xác hơn
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as face_mesh:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Không thể đọc frame từ camera!")
                break
                
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            # Hiển thị thông tin hướng dẫn
            cv2.rectangle(frame, (0, 0), (640, 60), (0, 0, 0), -1)
            cv2.putText(frame, "0:BT/Mo mat  1:Nham mat  3:Quay trai  4:Quay phai  ESC:Thoat", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            
            label = -1
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('0'):
                label = 0
                print(f"✅ Đã gán nhãn: 0 (BÌNH THƯỜNG)")
            elif key == ord('1'):
                label = 1
                print(f"✅ Đã gán nhãn: 1 (NHẮM MẮT)")
            elif key == ord('3'):
                label = 3
                print(f"✅ Đã gán nhãn: 3 (QUAY TRÁI)")
            elif key == ord('4'):
                label = 4
                print(f"✅ Đã gán nhãn: 4 (QUAY PHẢI)")
            elif key == 27:  # ESC
                print("\nĐang thoát...")
                break
            
            status_text = "DANG QUET..."
            status_color = (255, 255, 255)
            ear_display = ""
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                
                # Lấy tọa độ mắt
                left_eye_points = [(face_landmarks.landmark[idx].x * w, 
                                   face_landmarks.landmark[idx].y * h) for idx in LEFT_EYE_IDX]
                right_eye_points = [(face_landmarks.landmark[idx].x * w, 
                                    face_landmarks.landmark[idx].y * h) for idx in RIGHT_EYE_IDX]
                
                # Tính EAR
                left_ear = calculate_ear(left_eye_points)
                right_ear = calculate_ear(right_eye_points)
                
                # Lấy tọa độ mũi và cằm
                nose_lm = face_landmarks.landmark[NOSE_TIP_IDX]
                chin_lm = face_landmarks.landmark[CHIN_IDX]
                nose_x, nose_y = nose_lm.x, nose_lm.y
                chin_x, chin_y = chin_lm.x, chin_lm.y
                
                # Tính EAR trung bình
                avg_ear = (left_ear + right_ear) / 2
                
                # Hiển thị giá trị EAR
                ear_display = f"L-EAR:{left_ear:.3f} R-EAR:{right_ear:.3f} AVG:{avg_ear:.3f}"
                
                # Tự động phát hiện trạng thái mắt
                if avg_ear < 0.18:
                    eye_status = "⚠️ DANG NHAM MAT"
                    eye_color = (0, 0, 255)
                elif avg_ear < 0.22:
                    eye_status = "⚠️ CHOP MAT"
                    eye_color = (0, 165, 255)
                else:
                    eye_status = "✅ MAT MO"
                    eye_color = (0, 255, 0)
                
                # Tự động phát hiện hướng mặt
                face_dir = get_face_direction(nose_x, chin_x)
                if face_dir == 3:
                    face_status = "QUAY TRAI"
                    face_color = (0, 165, 255)
                elif face_dir == 4:
                    face_status = "QUAY PHAI"
                    face_color = (0, 165, 255)
                else:
                    face_status = "THANG"
                    face_color = (0, 255, 0)
                
                # Vẽ các điểm mốc
                # Vẽ mũi (đỏ)
                cv2.circle(frame, (int(nose_x * w), int(nose_y * h)), 5, (0, 0, 255), -1)
                # Vẽ cằm (xanh dương)
                cv2.circle(frame, (int(chin_x * w), int(chin_y * h)), 5, (255, 0, 0), -1)
                
                # Vẽ đường nối mũi - cằm
                cv2.line(frame, (int(nose_x * w), int(nose_y * h)), 
                        (int(chin_x * w), int(chin_y * h)), (255, 255, 0), 2)
                
                # Vẽ mắt
                for p in left_eye_points + right_eye_points:
                    cv2.circle(frame, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)
                
                # Hiển thị thông tin trạng thái
                cv2.putText(frame, ear_display, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.55, (200, 200, 200), 1)
                cv2.putText(frame, f"Mat: {eye_status}", (10, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, eye_color, 1)
                cv2.putText(frame, f"Huong: {face_status}", (10, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, face_color, 1)
                
                # Ghi dữ liệu khi có nhãn
                if label != -1:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    writer.writerow([left_ear, right_ear, nose_x, nose_y, 
                                    chin_x, chin_y, label, timestamp])
                    status_text = f"✅ DA GHI NHAN: {label}"
                    status_color = (0, 255, 0)
                    print(f"📝 Ghi dữ liệu: EAR={avg_ear:.3f} | Label={label}")
                else:
                    status_text = "🟢 DANG QUET..."
                    status_color = (255, 255, 255)
            else:
                status_text = "❌ KHONG THAY MAT! Hay lui/xa camera"
                status_color = (0, 0, 255)
            
            cv2.putText(frame, status_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, status_color, 2)
            cv2.imshow("HUMG DMS - Thu thap du lieu nang cao", frame)

print(f"\n✅ Hoan thanh! Du lieu duoc luu tai: {OUTPUT_FILENAME}")
cap.release()
cv2.destroyAllWindows()