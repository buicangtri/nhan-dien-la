import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pre  # Gọi nguyên vẹn file tiền xử lý ảnh của học sinh

# 1. Cấu hình trang web
st.set_page_config(page_title="Nhận diện bệnh trên lá cây", page_icon="🌿", layout="centered")
st.title("🌿 Hệ thống nhận diện bệnh trên lá cây")
st.write("Chọn ảnh từ thư viện hoặc chụp trực tiếp bằng camera điện thoại để kiểm tra.")

# 2. Nạp mô hình (dùng cache để web chạy mượt, không phải nạp lại mỗi lần đổi ảnh)
@st.cache_resource
def load_student_model():
    return tf.keras.models.load_model("best_lush_green_last_800-run_6.keras")

model = load_student_model()
LABELS = [
    "Khỏe mạnh (Healthy)",
    "Xoăn lá (Curled)",
    "Đốm lá (Spot)",
    "Vàng lá (Yellowing)"
]

# 3. Nút chọn ảnh từ thư viện (trên điện thoại tự động có thêm tùy chọn mở Camera)
uploaded_file = st.file_uploader("Tải ảnh lá cây lên (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Hiển thị ảnh gốc người dùng vừa chọn
    image = Image.open(uploaded_file)
    st.image(image, caption="Ảnh đã chọn", use_container_width=True)

    # Đưa ảnh qua hàm tiền xử lý của học sinh (lọc màu xanh HSV & cắt khung lá)
    img_rgb = np.array(image.convert("RGB"))
    processed_img = pre.preprocessing(img_rgb)

    if processed_img is None:
        st.error("⚠️ Không nhận diện được vùng lá cây màu xanh trong ảnh. Vui lòng chọn ảnh khác rõ nét hơn!")
    else:
        # Chạy dự đoán bằng mô hình của học sinh
        img_input = np.expand_dims(processed_img, axis=0)
        prediction = model.predict(img_input)[0]

        best_idx = int(np.argmax(prediction))
        confidence = prediction[best_idx] * 100

        # Hiển thị kết quả chính
        st.success(f"**Kết quả chẩn đoán:** {LABELS[best_idx]} — Độ tin cậy: **{confidence:.2f}%**")

        # Hiển thị chi tiết xác suất 4 nhãn
        st.subheader("Chi tiết xác suất từng trạng thái:")
        for i, label in enumerate(LABELS):
            prob = float(prediction[i])
            st.write(f"- **{label}:** {prob * 100:.2f}%")
            st.progress(prob)