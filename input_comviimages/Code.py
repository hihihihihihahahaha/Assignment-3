import cv2
import numpy as np
import os

# TỰ ĐỘNG TÌM THƯ MỤC INPUT ĐÚNG (dù script ở đâu)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Thử tìm input_comviimages ở các vị trí phổ biến
possible_input_paths = [
    os.path.join(SCRIPT_DIR, 'input_comviimages'),
    os.path.join(SCRIPT_DIR, '..', 'input_comviimages'),
    os.path.join(SCRIPT_DIR, '..', '..', 'input_comviimages'),
    os.path.join(SCRIPT_DIR, 'input_comviimages'),  # nếu script trong Assignment 3
]

INPUT_FOLDER = None
for path in possible_input_paths:
    if os.path.exists(path):
        INPUT_FOLDER = path
        break

if INPUT_FOLDER is None:
    print("LỖI: Không tìm thấy thư mục input_comviimages ở bất kỳ vị trí nào.")
    print("Vui lòng kiểm tra cấu trúc thư mục:")
    print("Assignment 3/")
    print("├── input_comviimages/")
    print("│   ├── IM1.jpg")
    print("│   └── ...")
    print("└── Code.py (hoặc script của bạn)")
    exit(1)

OUTPUT_FOLDER = os.path.join(os.path.dirname(INPUT_FOLDER), 'output_images')

print("INPUT:", INPUT_FOLDER, "exists?", os.path.exists(INPUT_FOLDER))
print("OUTPUT:", OUTPUT_FOLDER)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# THAM SỐ TUNING - detect 2 lane + right bám vạch trắng giữa
CANNY_LOW = 15
CANNY_HIGH = 180

HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 20
HOUGH_MIN_LINE_LEN = 30
HOUGH_MAX_LINE_GAP = 350

ROI_TOP_RATIO = 0.58
ROI_LEFT_TOP = 0.28
ROI_RIGHT_TOP = 0.72

LANE_COLOR = (0, 0, 255)
LANE_THICKNESS = 7

def get_roi_vertices(h, w):
    return np.array([[
        (0, h),
        (w, h),
        (int(w * ROI_RIGHT_TOP), int(h * ROI_TOP_RATIO)),
        (int(w * ROI_LEFT_TOP), int(h * ROI_TOP_RATIO))
    ]], dtype=np.int32)

def process_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Không đọc được: {img_path}")
        return None

    h, w = img.shape[:2]

    if h > 900:
        scale = 900 / h
        img = cv2.resize(img, None, fx=scale, fy=scale)
        h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

    mask = np.zeros_like(edges)
    vertices = get_roi_vertices(h, w)
    cv2.fillPoly(mask, vertices, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(masked_edges, HOUGH_RHO, HOUGH_THETA,
                            HOUGH_THRESHOLD, np.array([]),
                            minLineLength=HOUGH_MIN_LINE_LEN,
                            maxLineGap=HOUGH_MAX_LINE_GAP)

    left_lines = []   # (slope, intercept, length)
    right_lines = []

    if lines is not None and len(lines) > 0:
        print(f"{os.path.basename(img_path)}: Detected {len(lines)} segments")
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x1 == x2: continue

            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.2: continue

            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            intercept = y1 - slope * x1
            x_mid = (x1 + x2) / 2.0

            if slope < 0 and x_mid < w * 0.50:
                left_lines.append((slope, intercept, length))

            elif slope > 0 and x_mid > w * 0.35 and x_mid < w * 0.70:
                right_lines.append((slope, intercept, length))
    else:
        print(f"{os.path.basename(img_path)}: No lines detected")

    left_fit = right_fit = None

    if left_lines:
        weights = [l for _, _, l in left_lines]
        left_fit = (
            np.average([s for s, _, _ in left_lines], weights=weights),
            np.average([i for _, i, _ in left_lines], weights=weights)
        )

    if right_lines:
        weights = [l for _, _, l in right_lines]
        right_fit = (
            np.average([s for s, _, _ in right_lines], weights=weights),
            np.average([i for _, i, _ in right_lines], weights=weights)
        )
        print(f"Right from {len(right_lines)} segments")
    else:
        if lines is not None:
            candidates = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x1 == x2: continue
                slope = (y2 - y1) / (x2 - x1)
                if slope > 0.2:
                    intercept = y1 - slope * x1
                    xb = x1 if y1 > y2 else x2
                    length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                    candidates.append((slope, intercept, xb, length))
            if candidates:
                best = max(candidates, key=lambda c: c[2] + c[3])
                right_fit = (best[0], best[1])
                print("Fallback right used")

    overlay = np.zeros_like(img)
    y_bottom = h - 1
    y_top = int(h * ROI_TOP_RATIO)

    if left_fit:
        slope, inter = left_fit
        if abs(slope) > 1e-5:
            x_bottom = int((y_bottom - inter) / slope)
            x_top = int((y_top - inter) / slope)
            x_bottom = max(0, min(x_bottom, w-1))
            x_top = max(0, min(x_top, w-1))
            cv2.line(overlay, (x_bottom, y_bottom), (x_top, y_top), LANE_COLOR, LANE_THICKNESS)

    if right_fit:
        slope, inter = right_fit
        if abs(slope) > 1e-5:
            x_bottom = int((y_bottom - inter) / slope)
            x_top = int((y_top - inter) / slope)
            x_bottom = max(0, min(x_bottom, w-1))
            x_top = max(0, min(x_top, w-1))

            if left_fit:
                xl_bottom = int((y_bottom - left_fit[1]) / left_fit[0])
                desired_width = int(w * 0.34)  # điều chỉnh nếu lệch
                if x_bottom - xl_bottom < desired_width:
                    x_bottom = xl_bottom + desired_width
                    x_bottom = min(w-1, x_bottom)

            cv2.line(overlay, (x_bottom, y_bottom), (x_top, y_top), LANE_COLOR, LANE_THICKNESS)

    result = cv2.addWeighted(img, 0.75, overlay, 1.0, 0)
    return result


if __name__ == "__main__":
    if not os.path.exists(INPUT_FOLDER):
        print(f"LỖI: Không tìm thấy {INPUT_FOLDER}")
        exit(1)

    image_files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    if not image_files:
        print(f"Không có ảnh trong {INPUT_FOLDER}")
        exit(1)

    print(f"Xử lý {len(image_files)} ảnh...\n")

    for i, fname in enumerate(image_files, 1):
        in_path = os.path.join(INPUT_FOLDER, fname)
        print(f"[{i}/{len(image_files)}] {fname}")

        res = process_image(in_path)
        if res is not None:
            out_path = os.path.join(OUTPUT_FOLDER, fname)
            cv2.imwrite(out_path, res)
            print(f"   → Đã lưu: {fname}")

    print(f"\nHoàn tất! Xem kết quả trong: {OUTPUT_FOLDER}")