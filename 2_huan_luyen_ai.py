import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
import seaborn as sns
import matplotlib.pyplot as plt

# ==================== CẤU HÌNH ====================
DATA_INPUT = 'driver_ear_data.csv'
MODEL_OUTPUT = 'driver_ear_model.pkl'

print("=" * 60)
print("=== HUMG DMS: HUẤN LUYỆN MÔ HÌNH RANDOM FOREST NÂNG CAO ===")
print("=" * 60)

# Kiểm tra file dữ liệu
if not os.path.exists(DATA_INPUT):
    print(f"❌ LỖI: Không tìm thấy file '{DATA_INPUT}'!")
    print("Vui lòng chạy file 1_thu_thap_data.py trước để thu thập dữ liệu")
    exit()

# Đọc dữ liệu
data = pd.read_csv(DATA_INPUT)
print(f"\n📊 Đã đọc {len(data)} dòng dữ liệu")

# Hiển thị phân phối nhãn
print("\n📈 Phân phối nhãn hiện tại:")
label_counts = data['label'].value_counts().sort_index()
for label, count in label_counts.items():
    label_name = {0: "Bình thường", 1: "Nhắm mắt", 3: "Quay trái", 4: "Quay phải"}.get(label, str(label))
    print(f"   Nhãn {label} ({label_name}): {count} mẫu ({count/len(data)*100:.1f}%)")

# Chọn features
feature_columns = ['left_ear', 'right_ear', 'nose_x', 'nose_y']
X = data[feature_columns]
y = data['label']

# Chuẩn hóa dữ liệu (tùy chọn nhưng nên có)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Chia tập train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n🔪 Chia dữ liệu:")
print(f"   Tập train: {len(X_train)} mẫu")
print(f"   Tập test: {len(X_test)} mẫu")

# Huấn luyện mô hình với tham số tối ưu
print("\n🤖 Đang huấn luyện mô hình Random Forest...")

ai_model = RandomForestClassifier(
    n_estimators=150,        # Tăng số cây
    max_depth=12,            # Tăng depth
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced'  # Cân bằng dữ liệu mất cân bằng
)

ai_model.fit(X_train, y_train)

# Đánh giá
y_pred = ai_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📊 KẾT QUẢ ĐÁNH GIÁ:")
print(f"   Độ chính xác: {accuracy * 100:.2f}%")

# Cross-validation
cv_scores = cross_val_score(ai_model, X_scaled, y, cv=5)
print(f"   Cross-validation (5-fold): {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

# Báo cáo chi tiết
print("\n📋 Báo cáo phân loại chi tiết:")
target_names = ['Bình thường (0)', 'Nhắm mắt (1)', 'Quay trái (3)', 'Quay phải (4)']
print(classification_report(y_test, y_pred, target_names=target_names))

# Vẽ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['BT(0)', 'Nhom(1)', 'Trai(3)', 'Phai(4)'],
            yticklabels=['BT(0)', 'Nhom(1)', 'Trai(3)', 'Phai(4)'])
plt.title('Confusion Matrix - Random Forest Classifier')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n📸 Đã lưu confusion matrix tại 'confusion_matrix.png'")

# Lưu mô hình và scaler
with open(MODEL_OUTPUT, 'wb') as f:
    pickle.dump({
        'model': ai_model,
        'scaler': scaler,
        'features': feature_columns
    }, f)
print(f"\n💾 Đã lưu mô hình thành công: '{MODEL_OUTPUT}'")

# Phân tích feature importance
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': ai_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🎯 Feature Importance:")
for _, row in feature_importance.iterrows():
    print(f"   {row['feature']}: {row['importance']:.3f}")

print("\n✅ Huấn luyện hoàn tất!")