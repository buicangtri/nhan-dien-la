import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pre  # Gọi nguyên vẹn file tiền xử lý ảnh của học sinh

# 1. Cấu hình trang web
st.set_page_config(page_title="Nhận diện bệnh trên lá cây", page_icon="🌿", layout="centered")
st.title("🌿 Hệ thống nhận diện bệnh trên lá cây")

# 2. Nạp mô hình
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

# 3. Chia 2 tab: Chụp trực tiếp hoặc Tải từ thư viện
tab1, tab2 = st.tabs(["📸 Chụp ảnh trực tiếp", "📁 Chọn từ thư viện"])

image_source = None

with tab1:
    camera_photo = st.camera_input("Đưa lá cây vào khung hình và bấm nút chụp")
    if camera_photo is not None:
        image_source = camera_photo

with tab2:
    uploaded_file = st.file_uploader("Tải ảnh lá cây lên (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_source = uploaded_file

# 4. Xử lý và dự đoán khi đã có ảnh từ một trong hai nguồn
if image_source is not None:
    image = Image.open(image_source)
    st.image(image, caption="Ảnh đang kiểm tra", use_container_width=True)

    # Đưa ảnh qua hàm tiền xử lý của học sinh
    img_rgb = np.array(image.convert("RGB"))
    processed_img = pre.preprocessing(img_rgb)

    if processed_img is None:
        st.error("⚠️ Không nhận diện được vùng lá cây màu xanh trong ảnh. Vui lòng chụp lại rõ nét trên nền sáng!")
    else:
        img_input = np.expand_dims(processed_img, axis=0)
        prediction = model.predict(img_input)[0]

        best_idx = int(np.argmax(prediction))
        confidence = prediction[best_idx] * 100

        st.success(f"**Kết quả chẩn đoán:** {LABELS[best_idx]} — Độ tin cậy: **{confidence:.2f}%**")

        st.subheader("Chi tiết xác suất từng trạng thái:")
        for i, label in enumerate(LABELS):
            prob = float(prediction[i])
            st.write(f"- **{label}:** {prob * 100:.2f}%")
            st.progress(prob)
