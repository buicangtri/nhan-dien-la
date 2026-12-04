import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pre

# 1. Cấu hình trang web màn hình rộng (Widescreen Kiosk)
st.set_page_config(
    page_title="LeafGuard AI • Trạm Chẩn Đoán Bệnh Lá Cây",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. CSS tùy biến cho phong cách Emerald Dark Tech
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1360px;
    }

    /* Banner đầu trang */
    .kiosk-header {
        background: linear-gradient(135deg, #062c22 0%, #064e3b 55%, #047857 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 1.3rem 1.8rem;
        margin-bottom: 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
    }
    .kiosk-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #ecfdf5;
        margin: 0;
        letter-spacing: -0.4px;
    }
    .kiosk-sub {
        font-size: 0.92rem;
        color: #a7f3d0;
        margin: 0.25rem 0 0 0;
    }
    .status-pill-group {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .status-pill {
        background: rgba(6, 78, 59, 0.75);
        border: 1px solid #34d399;
        color: #ecfdf5;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Tiêu đề từng khu vực */
    .panel-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #34d399;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #1f2937;
        padding-bottom: 0.4rem;
    }

    /* Thẻ kết quả chẩn đoán */
    .diag-card {
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        border: 1px solid;
        margin-bottom: 1rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .diag-healthy {
        background: linear-gradient(145deg, rgba(6, 78, 59, 0.55), rgba(16, 185, 129, 0.15));
        border-color: #10b981;
        color: #ecfdf5;
    }
    .diag-curled {
        background: linear-gradient(145deg, rgba(30, 58, 138, 0.55), rgba(59, 130, 246, 0.15));
        border-color: #3b82f6;
        color: #eff6ff;
    }
    .diag-spot {
        background: linear-gradient(145deg, rgba(127, 29, 29, 0.55), rgba(239, 68, 68, 0.15));
        border-color: #ef4444;
        color: #fef2f2;
    }
    .diag-yellow {
        background: linear-gradient(145deg, rgba(113, 63, 18, 0.55), rgba(234, 179, 8, 0.15));
        border-color: #eab308;
        color: #fefce8;
    }

    .diag-main {
        font-size: 1.45rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
    }
    .diag-desc {
        font-size: 0.92rem;
        opacity: 0.9;
        margin: 0;
    }

    /* Khung chờ */
    .standby-box {
        background: #111827;
        border: 1px dashed #374151;
        border-radius: 14px;
        padding: 3rem 1.5rem;
        text-align: center;
        color: #9ca3af;
    }
</style>
""", unsafe_allow_html=True)

# 3. Khởi tạo trạng thái lưu trữ trong phiên làm việc (Session State)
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

if "current_image" not in st.session_state:
    st.session_state.current_image = None
if "last_source_id" not in st.session_state:
    st.session_state.last_source_id = None
if "diag_result" not in st.session_state:
    st.session_state.diag_result = None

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
        "css": "diag-healthy",
        "desc": "Phiến lá xanh đồng đều, bề mặt phẳng, không phát hiện đốm bệnh hay biến dạng cấu trúc."
    },
    {
        "name": "Xoăn lá (Curled)",
        "icon": "🌀",
        "css": "diag-curled",
        "desc": "Mép hoặc phiến lá có dấu hiệu biến dạng, co rút, uốn lượn bất thường."
    },
    {
        "name": "Đốm lá (Spot)",
        "icon": "🔴",
        "css": "diag-spot",
        "desc": "Xuất hiện các đốm hoại tử màu nâu/xám hoặc quầng vàng cục bộ trên bề mặt phiến lá."
    },
    {
        "name": "Vàng lá (Yellowing)",
        "icon": "🟡",
        "css": "diag-yellow",
        "desc": "Sắc tố diệp lục suy giảm trên diện rộng, phiến lá chuyển sang tông vàng nhạt hoặc vàng úa."
    }
]

# 5. Sidebar hướng dẫn
with st.sidebar:
    st.markdown("### 📋 Quy chuẩn đặt mẫu vật")
    st.info(
        "• Đặt **1 chiếc lá đơn lẻ** trên nền trắng hoặc nền trơn đồng màu.\n"
        "• Giữ ánh sáng tán xạ đều, tránh bóng râm gắt hoặc ánh đèn rọi trực tiếp.\n"
        "• Bấm **Chẩn đoán bệnh lá** để phân tích hoặc chạy lại sau khi chỉnh thông số."
    )
    st.markdown("### 🧬 4 Nhãn phân loại")
    st.markdown(
        "- ✅ **Khỏe mạnh** *(Healthy)*\n"
        "- 🌀 **Xoăn lá** *(Curled)*\n"
        "- 🔴 **Đốm lá** *(Spot)*\n"
        "- 🟡 **Vàng lá** *(Yellowing)*"
    )
    st.divider()
    st.caption("Mô hình: CNN lush_green_8 • Kích thước: 224×224 px")

# 6. Header Kiosk
st.markdown("""
<div class="kiosk-header">
    <div>
        <div class="kiosk-title">🌿 HỆ THỐNG NHẬN DIỆN BỆNH TRÊN LÁ CÂY</div>
        <div class="kiosk-sub">Trạm phân tích thị giác máy tính thời gian thực • Mô hình mạng nơ-ron tích chập (CNN)</div>
    </div>
    <div class="status-pill-group">
        <span class="status-pill">● Sẵn sàng nhận diện</span>
        <span class="status-pill">CNN: lush_green_8</span>
        <span class="status-pill">224 × 224 px</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 7. Bảng tinh chỉnh nâng cao
with st.expander("⚙️ Tùy chọn nâng cao: Tinh chỉnh thông số tiền xử lý ảnh (pre.py)"):
    col_a, col_b = st.columns(2, gap="large")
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
            help="Tắt nếu ánh sáng khu trưng bày quá gắt gây bóng lóa làm nhầm lá xanh sang lá xoăn."
        )
        clahe_clip = st.slider(
            "Mức tăng tương phản (Clip Limit)",
            min_value=0.5, max_value=3.0, step=0.1,
            key="clahe_clip",
            disabled=not st.session_state["use_clahe"],
            help="Giữ mức thấp (0.8–1.2) cho lá xanh; tăng nhẹ (1.5–2.0) khi đốm bệnh bị mờ."
        )

    st.button("🔄 Khôi phục thông số mặc định", on_click=reset_params)

# 8. Bố cục chính 2 cột song song
left_pane, right_pane = st.columns([1.05, 1.15], gap="large")

with left_pane:
    st.markdown('<div class="panel-title">1. Thu nhận hình ảnh mẫu vật</div>', unsafe_allow_html=True)
    tab_cam, tab_file = st.tabs(["🎥 Chụp từ Webcam / Điện thoại", "📁 Tải ảnh mẫu có sẵn"])

    new_source = None
    with tab_cam:
        camera_photo = st.camera_input("Đưa lá cây vào khung hình webcam và bấm Take Photo")
        if camera_photo is not None:
            new_source = camera_photo

    with tab_file:
        uploaded_file = st.file_uploader("Chọn tệp ảnh từ máy tính (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            new_source = uploaded_file

    # Lưu ảnh mới vào bộ nhớ tạm nếu người dùng vừa chụp hoặc vừa tải ảnh khác
    if new_source is not None:
        source_id = f"{new_source.name}_{new_source.size}"
        if source_id != st.session_state.last_source_id:
            st.session_state.current_image = Image.open(new_source).convert("RGB")
            st.session_state.last_source_id = source_id
            st.session_state.diag_result = None  # Xóa kết quả cũ khi có ảnh mới

    # Hiển thị nút bấm Chẩn đoán nổi bật ngay bên dưới khung thu nhận ảnh
    if st.session_state.current_image is not None:
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        run_diag = st.button(
            "🔍 CHẨN ĐOÁN BỆNH LÁ NGAY",
            type="primary",
            use_container_width=True
        )
        if run_diag:
            img_rgb = np.array(st.session_state.current_image)
            with st.spinner("Đang tách nền HSV và chạy mạng nơ-ron tích chập..."):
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
                st.session_state.diag_result = {"status": "error"}
            else:
                img_input = np.expand_dims(processed_img, axis=0)
                prediction = model.predict(img_input)[0]
                st.session_state.diag_result = {
                    "status": "ok",
                    "processed_img": processed_img,
                    "prediction": prediction
                }

with right_pane:
    st.markdown('<div class="panel-title">2. Phân tích thị giác & Kết quả chẩn đoán</div>', unsafe_allow_html=True)

    if st.session_state.current_image is None:
        st.markdown("""
        <div class="standby-box">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🔬</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #e5e7eb;">Chưa có dữ liệu ảnh mẫu</div>
            <p style="font-size: 0.9rem; margin-top: 0.4rem;">
                Hãy chụp ảnh từ webcam hoặc tải tệp ảnh ở cột bên trái, sau đó bấm nút <b>🔍 CHẨN ĐOÁN BỆNH LÁ NGAY</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.diag_result is None:
        # Đã có ảnh nhưng chưa bấm nút Chẩn đoán
        st.image(st.session_state.current_image, caption="Ảnh mẫu sẵn sàng phân tích", use_container_width=True)
        st.info("👈 Ảnh đã được nạp. Hãy bấm nút **🔍 CHẨN ĐOÁN BỆNH LÁ NGAY** ở cột bên trái để xem kết quả!")

    elif st.session_state.diag_result["status"] == "error":
        st.error("⚠️ Không tìm thấy vùng lá cây phù hợp với ngưỡng màu hiện tại! Hãy mở **Tùy chọn nâng cao**, giảm nhẹ **Saturation / Value tối thiểu**, sau đó bấm lại nút **🔍 CHẨN ĐOÁN BỆNH LÁ NGAY**.")

    else:
        processed_img = st.session_state.diag_result["processed_img"]
        prediction = st.session_state.diag_result["prediction"]
        best_idx = int(np.argmax(prediction))
        confidence = float(prediction[best_idx]) * 100
        res = CLASS_INFO[best_idx]

        # Thẻ kết luận chính
        st.markdown(f"""
        <div class="diag-card {res['css']}">
            <div class="diag-main">{res['icon']} {res['name']} — {confidence:.1f}%</div>
            <div class="diag-desc">{res['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Chia đôi phần dưới cột phải: Ảnh đã tách vùng lá & Biểu đồ xác suất 4 nhãn
        sub_img, sub_chart = st.columns([0.85, 1.15], gap="medium")

        with sub_img:
            st.image(processed_img, caption="Vùng lá đã trích xuất (224×224)", use_container_width=True)

        with sub_chart:
            st.markdown("**Độ tin cậy từng trạng thái:**")
            for i, info in enumerate(CLASS_INFO):
                prob = float(prediction[i])
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"<span style='font-size:0.88rem;'>{info['icon']} {info['name'].split(' (')[0]}</span>", unsafe_allow_html=True)
                c2.markdown(f"<div style='text-align:right; font-size:0.88rem; font-weight:700; color:#34d399;'>{prob*100:.1f}%</div>", unsafe_allow_html=True)
                st.progress(prob)

        st.caption("💡 Mẹo: Nếu muốn thử bộ thông số lọc màu mới trên chính bức ảnh này, hãy mở **Tùy chọn nâng cao**, kéo thanh trượt rồi bấm lại nút **🔍 CHẨN ĐOÁN BỆNH LÁ NGAY**.")
