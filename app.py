import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pre

# 1. Cấu hình trang web
st.set_page_config(page_title="Nhận diện bệnh trên lá cây", page_icon="🌿", layout="centered")
st.title("🌿 Hệ thống nhận diện bệnh trên lá cây")
st.caption("Hướng dẫn: Chụp hoặc chọn ảnh 1 chiếc lá đơn lẻ trên nền đồng màu, ánh sáng đều để đạt độ chính xác cao nhất.")

# 2. Giá trị mặc định an toàn cho các thông số tiền xử lý
DEFAULTS = {
    "hue_range": (10, 90),
    "sat_min": 30,
    "val_min": 25,
    "morph_size": 15,
    "pad_percent": 8,
    "use_clahe": True,
    "clahe_clip": 1.2,
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

def reset_params():
    for key, val in DEFAULTS.items():
        st.session_state[key] = val

# 3. Nạp mô hình của học sinh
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

# 4. Khu vực Tùy chọn nâng cao (thu gọn mặc định để giao diện luôn sạch đẹp)
with st.expander("⚙️ Tùy chọn nâng cao: Tinh chỉnh thông số tiền xử lý ảnh (pre.py)"):
    st.write("Điều chỉnh các ngưỡng lọc màu và ánh sáng phù hợp với môi trường báo cáo thực tế:")
    
    col_a, col_b = st.columns(2)
    with col_a:
        hue_min, hue_max = st.slider(
            "Dải sắc độ màu Hue (Vàng/Nâu → Xanh)",
            min_value=0, max_value=120,
            key="hue_range",
            help="Hạ mức thấp (5-15) để bắt tốt lá vàng/đốm nâu; nâng lên (20-25) để lọc bỏ nền màu vàng/gỗ."
        )
        sat_min = st.slider(
            "Độ bão hòa màu tối thiểu (Saturation)",
            min_value=10, max_value=100,
            key="sat_min",
            help="Tăng giá trị này giúp loại bỏ nền trắng xám hoặc bóng đổ nhạt màu."
        )
        val_min = st.slider(
            "Độ sáng tối thiểu (Value)",
            min_value=10, max_value=100,
            key="val_min",
            help="Tăng giá trị này để cắt bỏ vùng bóng tối phía sau lá."
        )

    with col_b:
        morph_size = st.slider(
            "Kích thước lấp lỗ đốm bệnh (Morphology)",
            min_value=3, max_value=31, step=2,
            key="morph_size",
            help="Giúp lấp đầy các vết đốm sẫm màu bên trong lá để khung cắt không bị đứt gãy."
        )
        pad_percent = st.slider(
            "Mở rộng lề khung cắt (%)",
            min_value=0, max_value=25,
            key="pad_percent",
            help="Nới rộng khung cắt xung quanh lá để không làm mất phần mép lá bị xoăn hoặc cháy viền."
        )
        use_clahe = st.checkbox(
            "Bật cân bằng sáng cục bộ (CLAHE)",
            key="use_clahe",
            help="Tắt mục này nếu ánh sáng phòng quá gắt gây bóng lóa làm nhầm lá xanh sang lá xoăn."
        )
        clahe_clip = st.slider(
            "Mức tăng tương phản ánh sáng (Clip Limit)",
            min_value=0.5, max_value=3.0, step=0.1,
            key="clahe_clip",
            disabled=not st.session_state["use_clahe"],
            help="Giữ mức thấp (0.8 - 1.2) cho lá xanh; tăng nhẹ (1.5 - 2.0) nếu đốm bệnh bị mờ."
        )

    st.button("🔄 Khôi phục thông số mặc định", on_click=reset_params)

# 5. Chia 2 tab: Chụp trực tiếp hoặc Tải từ thư viện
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

# 6. Xử lý và dự đoán theo đúng thông số học sinh đang chọn
if image_source is not None:
    image = Image.open(image_source)
    img_rgb = np.array(image.convert("RGB"))
    
    processed_img = pre.preprocessing(
        img_rgb,
        hue_min=hue_min,
        hue_max=hue_max,
        sat_min=sat_min,
        val_min=val_min,
        morph_size=morph_size,
        pad_ratio=pad_percent / 100.0,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip
    )

    if processed_img is None:
        st.error("⚠️ Không nhận diện được vùng lá cây theo ngưỡng màu hiện tại. Hãy thử mở 'Tùy chọn nâng cao' và giảm Saturation/Value tối thiểu!")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="1. Ảnh gốc đầu vào", use_container_width=True)
        with col2:
            st.image(processed_img, caption="2. Ảnh sau tiền xử lý (224×224)", use_container_width=True)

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
