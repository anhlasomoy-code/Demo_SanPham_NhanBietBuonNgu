import cv2
import mediapipe as mp
import numpy as np
import pickle
import winsound
import os
import time
import threading
from collections import deque
from datetime import datetime
from scipy.spatial import distance

# ==================== CẤU HÌNH ====================
MODEL_PATH = 'driver_ear_model.pkl'
OUTPUT_DIR = 'violations'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Ngưỡng EAR (khớp với P1)
EYE_CLOSED_THRESHOLD = 0.18      # Ngưỡng phát hiện nhắm mắt (giống P1)
SLEEP_TIMEOUT = 2.5              # 2.5 giây nhắm mắt → báo ngủ gật
HEAD_TURN_FRAMES = 2             # 2 frame liên tiếp → báo quay đầu
SAVE_COOLDOWN = 2.0              # Cooldown lưu ảnh (giây)

# Bộ lọc
WINDOW_SIZE = 3
SMOOTHING_FACTOR = 0.7

# Chỉ số mắt (giống P1)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
NOSE_TIP_IDX = 1
CHIN_IDX = 152

alarm_running = False

def list_cameras():
    """Liệt kê tất cả camera (giống P1)"""
    available_cams = []
    print("\nĐang quét camera...")
    print("-" * 50)
    for i in range(5):
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    available_cams.append((i, f"CAMERA {i}", f"{w}x{h}"))
                    print(f"  [{i}] - CAMERA {i} - {w}x{h}")
                cap.release()
        except:
            continue
    print("-" * 50)
    return available_cams

def select_camera():
    """Cho người dùng chọn camera (giống P1)"""
    cameras = list_cameras()
    if not cameras:
        print("❌ KHÔNG TÌM THẤY CAMERA NÀO!")
        return None
    print(f"\n📷 Tìm thấy {len(cameras)} camera:")
    for idx, (cam_id, cam_type, resolution) in enumerate(cameras):
        print(f"  {idx + 1}. Camera {cam_id} - {resolution}")
    print(f"\n  {len(cameras) + 1}. Thoát")
    while True:
        try:
            choice = int(input("\n👉 Chọn camera (nhập số thứ tự): "))
            if 1 <= choice <= len(cameras):
                selected_id = cameras[choice - 1][0]
                print(f"✅ Đã chọn Camera {selected_id}")
                return selected_id
            elif choice == len(cameras) + 1:
                return None
            else:
                print("❌ Lựa chọn không hợp lệ!")
        except ValueError:
            print("❌ Vui lòng nhập số!")

def calculate_ear(eye_landmarks):
    """Tính Eye Aspect Ratio (giống P1)"""
    if len(eye_landmarks) < 6:
        return 0.0
    A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def smooth_ear(new_ear, prev_ear, factor=0.7):
    """Làm mượt giá trị EAR"""
    if prev_ear is None:
        return new_ear
    return factor * prev_ear + (1 - factor) * new_ear

def play_alarm(frequency, duration, loop=False):
    """Phát còi báo động"""
    global alarm_running
    def beep():
        if loop:
            end_time = time.time() + duration
            while time.time() < end_time and alarm_running:
                winsound.Beep(frequency, 200)
                time.sleep(0.05)
        else:
            winsound.Beep(frequency, duration)
    if loop:
        alarm_running = True
        threading.Thread(target=beep, daemon=True).start()
    else:
        threading.Thread(target=beep, daemon=True).start()

def stop_alarm():
    """Dừng còi báo động"""
    global alarm_running
    alarm_running = False

def save_violation_image(frame, violation_type, details=""):
    """Lưu ảnh vi phạm"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{violation_type}_{timestamp}.jpg"
    filepath = os.path.join(OUTPUT_DIR, filename)
    img_copy = frame.copy()
    h, w = img_copy.shape[:2]
    cv2.rectangle(img_copy, (0, 0), (w, 60), (0, 0, 255), -1)
    cv2.putText(img_copy, f"VIOLATION: {violation_type}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img_copy, details, (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(filepath, img_copy)
    print(f"📸 Đã lưu ảnh: {filename}")

# ==================== KIỂM TRA MODEL ====================
print("=" * 60)
print("=== HUMG DMS: HỆ THỐNG GIÁM SÁT TÀI XẾ ===")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    print(f"❌ LỖI: Không tìm thấy '{MODEL_PATH}'!")
    print("Vui lòng chạy file 2_huan_luyen_ai.py trước")
    input("Nhấn Enter để thoát...")
    exit()

with open(MODEL_PATH, 'rb') as f:
    model_data = pickle.load(f)
    ai_brain = model_data['model']
    scaler = model_data.get('scaler', None)

print("✅ Đã tải mô hình thành công!")

# ==================== CHỌN CAMERA (GIỐNG P1) ====================
camera_index = select_camera()

if camera_index is None:
    print("Đã thoát chương trình!")
    exit()

cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print(f"❌ Không thể mở camera {camera_index}!")
    exit()

print(f"✅ Đã mở camera {camera_index} thành công!")
print("\n📋 HƯỚNG DẪN: Nhấn ESC để thoát")
print("=" * 60)

# ==================== KHỞI TẠO MEDIAPIPE (GIỐNG P1) ====================
mp_face_mesh = mp.solutions.face_mesh

# Biến trạng thái
eye_closed_start_time = None
sleep_violation_saved = False
turn_counter = 0
last_turn_direction = None
turn_violation_saved = False
last_save_time = 0
prev_left_ear = None
prev_right_ear = None
frame_count = 0
fps_start_time = time.time()
fps = 0

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("⚠️ Không thể đọc frame!")
            continue
            
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        # Tính FPS
        frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_start_time = time.time()
        
        # Mặc định
        status_text = "✅ AN TOAN: Tap trung lai xe"
        status_color = (0, 255, 0)
        
        # Hiển thị camera đang dùng (giống P1)
        cv2.putText(frame, f"Camera: {camera_index}", (10, 470), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            # Lấy tọa độ mắt (giống P1)
            left_eye_points = [(face_landmarks.landmark[idx].x * w, 
                               face_landmarks.landmark[idx].y * h) for idx in LEFT_EYE_IDX]
            right_eye_points = [(face_landmarks.landmark[idx].x * w, 
                                face_landmarks.landmark[idx].y * h) for idx in RIGHT_EYE_IDX]
            
            # Tính EAR và làm mượt
            raw_left_ear = calculate_ear(left_eye_points)
            raw_right_ear = calculate_ear(right_eye_points)
            
            left_ear = smooth_ear(raw_left_ear, prev_left_ear, SMOOTHING_FACTOR)
            right_ear = smooth_ear(raw_right_ear, prev_right_ear, SMOOTHING_FACTOR)
            
            prev_left_ear = left_ear
            prev_right_ear = right_ear
            
            # Lấy tọa độ mũi và cằm (giống P1)
            nose_lm = face_landmarks.landmark[NOSE_TIP_IDX]
            chin_lm = face_landmarks.landmark[CHIN_IDX]
            nose_x, nose_y = nose_lm.x, nose_lm.y
            chin_x, chin_y = chin_lm.x, chin_lm.y
            
            avg_ear = (left_ear + right_ear) / 2
            
            # Dự đoán từ AI
            features = np.array([[left_ear, right_ear, nose_x, nose_y]])
            if scaler is not None:
                features = scaler.transform(features)
            raw_prediction = ai_brain.predict(features)[0]
            
            current_time = time.time()
            
            # ========== PHÁT HIỆN NHẮM MẮT (GIỐNG P1) ==========
            both_eyes_closed = (left_ear < EYE_CLOSED_THRESHOLD and 
                               right_ear < EYE_CLOSED_THRESHOLD)
            
            if both_eyes_closed:
                if eye_closed_start_time is None:
                    eye_closed_start_time = current_time
                
                closed_duration = current_time - eye_closed_start_time
                
                if closed_duration >= SLEEP_TIMEOUT:
                    status_text = f"🚨 CANH BAO DO: TAI XE NGU GAT! ({closed_duration:.1f}s)"
                    status_color = (0, 0, 255)
                    
                    if not alarm_running:
                        play_alarm(2500, 999, loop=True)
                    
                    if not sleep_violation_saved and (current_time - last_save_time) > SAVE_COOLDOWN:
                        save_violation_image(frame, "SLEEP_DROWSY", f"Nham mat {closed_duration:.1f}s")
                        sleep_violation_saved = True
                        last_save_time = current_time
                else:
                    status_text = f"⚠️ CHOP MAT ({closed_duration:.1f}s)"
                    status_color = (0, 165, 255)
                    sleep_violation_saved = False
            else:
                # MẮT MỞ - TẮT CÒI NGAY
                if eye_closed_start_time is not None:
                    eye_closed_start_time = None
                
                if alarm_running:
                    stop_alarm()
                    alarm_running = False
                
                sleep_violation_saved = False
                
                # ========== PHÁT HIỆN QUAY ĐẦU (NHẠY HƠN) ==========
                # Dùng hình học mặt (giống P1)
                nose_chin_diff = nose_x - chin_x
                if nose_chin_diff > 0.04:
                    face_direction = 3  # Quay trái
                elif nose_chin_diff < -0.04:
                    face_direction = 4  # Quay phải
                else:
                    face_direction = 0
                
                # Kết hợp AI + hình học
                if raw_prediction in [3, 4] or face_direction in [3, 4]:
                    direction = raw_prediction if raw_prediction in [3, 4] else face_direction
                    dir_name = "TRAI" if direction == 3 else "PHAI"
                    
                    if last_turn_direction == direction:
                        turn_counter += 1
                    else:
                        turn_counter = 1
                        last_turn_direction = direction
                    
                    if turn_counter >= HEAD_TURN_FRAMES:
                        status_text = f"🚨 CANH BAO: MAT TAP TRUNG QUAY {dir_name}!"
                        status_color = (0, 0, 255)
                        
                        if not turn_violation_saved and (current_time - last_save_time) > SAVE_COOLDOWN:
                            save_violation_image(frame, f"HEAD_TURN_{dir_name}", f"Quay dau {dir_name}")
                            turn_violation_saved = True
                            last_save_time = current_time
                            play_alarm(1500, 300)
                    else:
                        status_text = f"⚠️ CHU Y: Tai xe quay {dir_name}"
                        status_color = (0, 165, 255)
                        turn_violation_saved = False
                else:
                    turn_counter = max(0, turn_counter - 1)
                    if turn_counter == 0:
                        last_turn_direction = None
                    turn_violation_saved = False
            
            # ========== VẼ ĐIỂM MỐC (GIỐNG P1) ==========
            # Vẽ mũi (đỏ)
            cv2.circle(frame, (int(nose_x * w), int(nose_y * h)), 5, (0, 0, 255), -1)
            # Vẽ cằm (xanh dương)
            cv2.circle(frame, (int(chin_x * w), int(chin_y * h)), 5, (255, 0, 0), -1)
            # Vẽ mắt (xanh lá)
            for p in left_eye_points + right_eye_points:
                cv2.circle(frame, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)
            
            # ========== HIỂN THỊ THÔNG TIN (GIỐNG P1) ==========
            # Hiển thị EAR
            cv2.putText(frame, f"EAR L:{left_ear:.3f} R:{right_ear:.3f} | FPS:{fps}", 
                       (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            
            # Hiển thị trạng thái mắt (giống P1)
            if avg_ear < 0.18:
                cv2.putText(frame, "TRANG THAI: DANG NHAM MAT", (10, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
            else:
                cv2.putText(frame, "TRANG THAI: MAT MO", (10, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            
            # Thanh tiến trình nhắm mắt
            if eye_closed_start_time is not None and not alarm_running:
                closed_dur = current_time - eye_closed_start_time
                bar_width = int((closed_dur / SLEEP_TIMEOUT) * 200)
                bar_width = min(200, bar_width)
                cv2.rectangle(frame, (10, 130), (10 + bar_width, 145), (0, 0, 255), -1)
                cv2.putText(frame, f"Nham mat: {closed_dur:.1f}/{SLEEP_TIMEOUT}s", 
                           (10, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Hiển thị quay đầu
            if turn_counter > 0 and last_turn_direction is not None:
                dir_name = "TRAI" if last_turn_direction == 3 else "PHAI"
                cv2.putText(frame, f"Quay {dir_name}: {turn_counter}/{HEAD_TURN_FRAMES}", 
                           (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        
        else:
            status_text = "❌ KHONG TIM THAY KHUON MAT!"
            status_color = (0, 0, 255)
            if alarm_running:
                stop_alarm()
                alarm_running = False
        
        # Hiển thị trạng thái chính
        cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, "ESC de thoat", (10, h - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("HUMG DMS - He thong giam sat tai xe", frame)
        
        # Thoát bằng ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

# ==================== DỌN DẸP ====================
if alarm_running:
    stop_alarm()
cap.release()
cv2.destroyAllWindows()
print(f"\n✅ Da thoat. Anh vi pham trong: {OUTPUT_DIR}/")