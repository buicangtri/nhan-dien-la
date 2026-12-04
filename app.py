import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pre

# 1. Cấu hình trang web
st.set_page_config(
    page_title="LeafGuard AI • Nhận diện bệnh lá cây",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Tùy biến CSS cho giao diện hiện đại, chuyên nghiệp
st.markdown("""
<style>
    /* Ẩn menu mặc định thừa của Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Khoảng cách tổng thể */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* Hero Header */
    .hero-box {
        background: linear-gradient(135deg, #064e3b 0%, #15803d 60%, #22c55e 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(22, 163, 74, 0.25);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        margin-top: 0.4rem;
        margin-bottom: 1rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.18);
        backdrop-filter: blur(4px);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }

    /* Khung thẻ nội dung */
    .card-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    /* Thẻ kết quả chẩn đoán */
    .result-banner {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .res-healthy { background: #f0fdf4; border-color: #16a34a; color: #14532d; }
    .res-curled  { background: #eff6ff; border-color: #2563eb; color: #1e3a8a; }
    .res-spot    { background: #fef2f2; border-color: #dc2626; color: #7f1d1d; }
    .res-yellow  { background: #fefce8; border-color: #ca8a04; color: #713f12; }

    .result-label {
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
    }
    .result-desc {
        font-size: 0.92rem;
        margin: 0;
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)

# 3. Giá trị mặc định an toàn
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

# 4. Nạp mô hình CNN của học sinh
@st.cache_resource
def load_student_model():
    return tf.keras.models.load_model("best_lush_green_last_800-run_6.keras")

model = load_student_model()

CLASS_INFO = [
    {
        "name": "Khỏe mạnh (Healthy)",
        "icon": "✅",
        "css": "res-healthy",
        "desc": "Phiến lá xanh đều, bề mặt phẳng, không phát hiện đốm hoại tử hay biến dạng cấu trúc."
    },
    {
        "name": "Xoăn lá (Curled)",
        "icon": "🌀",
        "css": "res-curled",
        "desc": "Mép hoặc phiến lá có dấu hiệu biến dạng, co rút, uốn lượn bất thường."
    },
    {
        "name": "Đốm lá (Spot)",
        "icon": "🔴",
        "css": "res-spot",
        "desc": "Xuất hiện các đốm màu nâu/xám hoặc quầng vàng cục bộ trên bề mặt phiến lá."
    },
    {
        "name": "Vàng lá (Yellowing)",
        "icon": "🟡",
        "css": "res-yellow",
        "desc": "Sắc tố diệp lục suy giảm trên diện rộng, lá chuyển sang tông vàng nhạt hoặc vàng úa."
    }
]

# 5. Thanh bên (Sidebar): Hướng dẫn & Thông tin đề tài
with st.sidebar:
    st.markdown("### 🌱 Hướng dẫn sử dụng")
    st.info(
        "1. Đặt **1 chiếc lá đơn lẻ** trên nền trắng hoặc nền đồng màu.\n"
        "2. Giữ ánh sáng tán xạ đều, tránh bóng râm gắt hoặc ánh đèn phản chiếu.\n"
        "3. Chụp trực tiếp bằng camera hoặc tải ảnh có sẵn lên hệ thống."
    )

    st.markdown("### 🧬 Các trạng thái nhận diện")
    st.markdown(
        "- ✅ **Khỏe mạnh** *(Healthy)*\n"
        "- 🌀 **Xoăn lá** *(Curled)*\n"
        "- 🔴 **Đốm lá** *(Spot)*\n"
        "- 🟡 **Vàng lá** *(Yellowing)*"
    )

    st.divider()
    st.caption("Mô hình lõi: **CNN lush_green_8** (224×224 RGB) • Tiền xử lý: **HSV Contour + CLAHE**")

# 6. Banner tiêu đề chính
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🌿 Hệ Thống Nhận Diện Bệnh Trên Lá Cây</div>
    <div class="hero-subtitle">Ứng dụng mạng nơ-ron tích chập (CNN) & xử lý ảnh thị giác máy tính hỗ trợ chẩn đoán sớm bệnh lý thực vật</div>
    <div class="badge-row">
        <span class="tech-badge">Kiến trúc: lush_green_8</span>
        <span class="tech-badge">Đầu vào: 224 × 224 px</span>
        <span class="tech-badge">Phân loại: 4 trạng thái</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 7. Bảng tinh chỉnh nâng cao (thu gọn gọn gàng)
with st.expander("⚙️ Tùy chọn nâng cao: Tinh chỉnh thông số tiền xử lý ảnh (pre.py)"):
    st.caption("Điều chỉnh ngưỡng lọc màu không gian HSV và cân bằng sáng phù hợp với điều kiện ánh sáng thực tế tại hội trường:")
    col_a, col_b = st.columns(2)
    with col_a:
        hue_min, hue_max = st.slider(
            "Dải sắc độ màu Hue (Vàng/Nâu → Xanh)",
            min_value=0, max_value=120,
            key="hue_range",
            help="Hạ mức thấp (5–15) để giữ vùng lá vàng/đốm nâu; tăng (18–25) để loại bỏ nền vàng/gỗ."
        )
        sat_min = st.slider(
            "Độ bão hòa màu tối thiểu (Saturation)",
            min_value=10, max_value=100,
            key="sat_min",
            help="Tăng giá trị này để lọc bỏ nền trắng xám hoặc bóng đổ nhạt."
        )
        val_min = st.slider(
            "Độ sáng tối thiểu (Value)",
            min_value=10, max_value=100,
            key="val_min",
            help="Tăng giá trị này để loại bỏ vùng bóng tối phía sau lá."
        )

    with col_b:
        morph_size = st.slider(
            "Kích thước lấp lỗ đốm bệnh (Morphology)",
            min_value=3, max_value=31, step=2,
            key="morph_size",
            help="Lấp đầy các vết đốm sẫm màu bên trong lá để khung cắt liền mạch."
        )
        pad_percent = st.slider(
            "Mở rộng lề khung cắt (%)",
            min_value=0, max_value=25,
            key="pad_percent",
            help="Nới rộng khung cắt xung quanh để không làm mất viền lá bị xoăn."
        )
        use_clahe = st.checkbox(
            "Bật cân bằng sáng cục bộ (CLAHE)",
            key="use_clahe",
            help="Tắt nếu ánh sáng phòng quá gắt gây bóng lóa làm nhầm lá xanh sang lá xoăn."
        )
        clahe_clip = st.slider(
            "Mức tăng tương phản (Clip Limit)",
            min_value=0.5, max_value=3.0, step=0.1,
            key="clahe_clip",
            disabled=not st.session_state["use_clahe"],
            help="Giữ mức thấp (0.8–1.2) cho lá xanh; tăng nhẹ (1.5–2.0) khi đốm bệnh bị mờ."
        )

    st.button("🔄 Khôi phục thông số mặc định", on_click=reset_params)

# 8. Khu vực nhập dữ liệu (2 Tab)
tab1, tab2 = st.tabs(["📁 Chọn ảnh từ thư viện", "📸 Chụp ảnh trực tiếp"])

image_source = None
with tab1:
    uploaded_file = st.file_uploader("Kéo thả hoặc chọn tệp ảnh lá cây (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_source = uploaded_file

with tab2:
    camera_photo = st.camera_input("Đưa chiếc lá vào giữa khung hình và bấm nút chụp")
    if camera_photo is not None:
        image_source = camera_photo

# 9. Xử lý và hiển thị kết quả trực quan
if image_source is not None:
    image = Image.open(image_source)
    img_rgb = np.array(image.convert("RGB"))

    with st.spinner("Đang tách vùng lá và phân tích đặc trưng CNN..."):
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
        st.error("⚠️ Không tách được vùng lá cây theo ngưỡng màu hiện tại. Hãy mở **Tùy chọn nâng cao** và giảm nhẹ **Saturation / Value tối thiểu**!")
    else:
        img_input = np.expand_dims(processed_img, axis=0)
        prediction = model.predict(img_input)[0]
        best_idx = int(np.argmax(prediction))
        confidence = float(prediction[best_idx]) * 100
        res = CLASS_INFO[best_idx]

        st.markdown("---")
        left_col, right_col = st.columns([1.15, 1], gap="large")

        with left_col:
            st.markdown("#### 🖼️ Trực quan hóa tiền xử lý")
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(image, caption="Ảnh gốc đầu vào", use_container_width=True)
            with img_c2:
                st.image(processed_img, caption="Vùng lá đã trích xuất (224×224)", use_container_width=True)

        with right_col:
            st.markdown("#### 📊 Kết quả chẩn đoán")
            st.markdown(f"""
            <div class="result-banner {res['css']}">
                <div class="result-label">{res['icon']} {res['name']} — {confidence:.1f}%</div>
                <div class="result-desc">{res['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Phân bổ xác suất dự đoán:**")
            for i, info in enumerate(CLASS_INFO):
                prob = float(prediction[i])
                c_label, c_val = st.columns([3, 1])
                c_label.write(f"{info['icon']} {info['name']}")
                c_val.markdown(f"<div style='text-align:right; font-weight:600;'>{prob*100:.2f}%</div>", unsafe_allow_html=True)
                st.progress(prob)
