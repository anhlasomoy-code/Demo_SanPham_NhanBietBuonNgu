 Hệ thống giám sát trạng thái người lái (DMS)

> Phát hiện ngủ gật và mất tập trung khi lái xe bằng EAR + Random Forest

---

 Giới thiệu

Hệ thống sử dụng webcam để giám sát tài xế, phát hiện:
- **Ngủ gật** – nhắm mắt liên tục ≥ 2.5 giây
- **Mất tập trung** – quay đầu trái/phải

✅ Tốc độ >30 FPS | ✅ Phản hồi <0.1s | ✅ Chạy được trên CPU thường

---

 Cài đặt

```bash
# Clone dự án
git clone https://github.com/anhlasomoy-code/Demo_SanPham_NhanBienBuonNgu.git
cd Demo_SanPham_NhanBienBuonNgu

# Cài thư viện
pip install opencv-python mediapipe scipy scikit-learn pandas numpy
Cách chạy
1. Thu thập dữ liệu
bash
python 1_thu_thap_data.py
Hướng dẫn nhấn phím:

Phím	Hành động
0	Bình thường (mắt mở, nhìn thẳng)
1	Nhắm mắt
3	Quay đầu sang trái
4	Quay đầu sang phải
ESC	Thoát
Thu thập mỗi loại ~200 ảnh để có kết quả tốt.

2. Huấn luyện mô hình
bash
python 2_huan_luyen_ai.py
→ Tạo file driver_ear_model.pkl

3. Chạy giám sát
bash
python 3_chay_he_thong_ai.py
→ Chọn camera → Bắt đầu giám sát → Nhấn ESC để thoát

Kết quả
Chỉ số	Giá trị
Độ chính xác	96.2%
FPS	>30
Phản hồi	<0.1s
📁 Cấu trúc
text
├── 1_thu_thap_data.py      # Thu thập dữ liệu
├── 2_huan_luyen_ai.py      # Huấn luyện model
├── 3_chay_he_thong_ai.py   # Chạy giám sát
├── driver_ear_model.pkl    # Model đã train (tạo sau file 2)
├── violations/             # Ảnh vi phạm (tự tạo)
└── file pdf du an.pdf      # Báo cáo chi tiết
👥 Thông tin
Sinh viên	Nguyễn Hoàng Anh
Lớp	RoBot & AI - K69
Giảng viên	TS. Nguyễn Đức Khoát
Trường	Đại học Mỏ - Địa chất
📹 Video demo
https://www.youtube.com/watch?v=8UHE_f2b8Is

📄 Báo cáo chi tiết
Xem file pdf du an.pdf
