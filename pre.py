import numpy as np
from PIL import Image
import cv2

def open_pic(path):
    img = Image.open(path)
    img = img.convert("RGB")
    return np.array(img)

def preprocessing(
    a,
    hue_min=10,
    hue_max=90,
    sat_min=30,
    val_min=25,
    morph_size=15,
    pad_ratio=0.08,
    use_clahe=True,
    clahe_clip=1.2
):
    # Chuyển từ RGB sang BGR để xử lý bằng OpenCV
    img = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    h_img, w_img = img.shape[:2]

    # 1. Làm mượt nhẹ để giảm nhiễu hạt camera
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. Chuyển sang không gian màu HSV theo dải thông số tùy chỉnh
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lower = np.array([hue_min, sat_min, val_min])
    upper = np.array([hue_max, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # 3. Lấp đầy lỗ hổng đốm bệnh bên trong lá
    k = max(3, int(morph_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None

    # 4. Ưu tiên chiếc lá nằm gần trung tâm khung hình và có diện tích đủ lớn
    center_x, center_y = w_img / 2.0, h_img / 2.0
    best_contour = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (w_img * h_img * 0.01):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w / 2.0, y + h / 2.0
        dist = np.hypot(cx - center_x, cy - center_y)
        
        score = area / (1.0 + dist * 0.5)
        if score > best_score:
            best_score = score
            best_contour = cnt

    if best_contour is None:
        best_contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(best_contour)

    # 5. Mở rộng khung cắt theo tỷ lệ lề cho phép
    pad_w = int(w * pad_ratio)
    pad_h = int(h * pad_ratio)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w_img, x + w + pad_w)
    y2 = min(h_img, y + h + pad_h)

    cropped = img[y1:y2, x1:x2]

    # 6. Cân bằng sáng cục bộ (CLAHE) có thể bật/tắt và chỉnh độ gắt
    if use_clahe and clahe_clip > 0:
        lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
        l, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge((l, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    else:
        enhanced = cropped

    # 7. Chuẩn hóa kích thước 224x224 và đưa về dải [0, 1]
    img_final = cv2.resize(enhanced, (224, 224))
    img_final = cv2.cvtColor(img_final, cv2.COLOR_BGR2RGB)
    arr_train = img_final.astype(np.float32) / 255.0
    return arr_train
