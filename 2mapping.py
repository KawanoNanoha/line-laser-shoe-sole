import cv2
import numpy as np
import os
import re
from PIL import Image as PILImage

BASE_DIR = "/home/claude/user_pipeline"
IMAGE_DIR = "/home/claude/testimg"
RESULT_DIR = os.path.join(BASE_DIR, "result")

STAGE1_DIR = os.path.join(RESULT_DIR, "01_horizontal_removed")
STAGE2_DIR = os.path.join(RESULT_DIR, "02_baseline")
STAGE3_DIR = os.path.join(RESULT_DIR, "03_groove")
STAGE4_DIR = os.path.join(RESULT_DIR, "04_mapping")

for d in [STAGE1_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR]:
    os.makedirs(d, exist_ok=True)

H1_LOW = 0
H1_HIGH = 12
H2_LOW = 168
H2_HIGH = 180
S_MIN = 30
V_MIN = 180

HORIZONTAL_ANGLE_MIN = -30
HORIZONTAL_ANGLE_MAX = 30
HOUGH_THRESHOLD = 20
MIN_LINE_LENGTH = 20
MAX_LINE_GAP = 10
LINE_REMOVE_THICKNESS = 7
MIN_FRAGMENT_HEIGHT = 10  # これより低い（横に長い）かたまりは横線の破片とみなして除去

SEARCH_MARGIN = 35
DEVIATION_THRESHOLD = 8
RED_WEAK_THRESHOLD = 100
BASELINE_DEGREE = 2
MAP_POINT_RADIUS = 2

# Tiltスキャン：Pan角をこの値に固定して撮影
FIXED_PAN_FOR_TILT_SCAN = 130
# Panスキャン：Tilt角をこの値に固定して撮影
# ※実際の撮影条件に合わせて調整すること
FIXED_TILT_FOR_PAN_SCAN = 150


def load_image(path):
    try:
        rgb = np.array(PILImage.open(path).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"画像読み込み失敗: {path}")
        print(f"  {e}")
        return None


def make_red_mask(img):
    # 呼び出し側で明るさ強調済みの画像を渡す前提
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([H1_LOW, S_MIN, V_MIN], dtype=np.uint8), np.array([H1_HIGH, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([H2_LOW, S_MIN, V_MIN], dtype=np.uint8), np.array([H2_HIGH, 255, 255], dtype=np.uint8))
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def remove_horizontal_lines(mask):
    result = mask.copy()
    lines = cv2.HoughLinesP(mask, rho=1, theta=np.pi / 180, threshold=HOUGH_THRESHOLD, minLineLength=MIN_LINE_LENGTH, maxLineGap=MAX_LINE_GAP)
    removed = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if HORIZONTAL_ANGLE_MIN <= angle <= HORIZONTAL_ANGLE_MAX:
                cv2.line(result, (x1, y1), (x2, y2), 0, LINE_REMOVE_THICKNESS)
                removed += 1
    # Houghの角度フィルタだけでは，交差点付近に横線の破片が
    # 消えきらずに残ることがある．残った破片は，縦線と違って
    # 高さ（縦方向の広がり）が小さいことを利用し，連結成分ごとに
    # 高さがMIN_HEIGHT未満のかたまりを追加で除去する。
    n, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
    cleaned = np.zeros_like(result)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_HEIGHT] >= MIN_FRAGMENT_HEIGHT:
            cleaned[labels == i] = 255
    result = cleaned

    return result, removed


def get_row_centers(mask, img, ref_x=None):
    """
    ref_x: {y: x} 形式の参考位置（前段の基準線など）。
    指定された場合，強さではなく「ref_xに一番近いクラスタ」を選ぶ。
    交差点付近で無関係な赤色領域を誤って選んでしまうのを防ぐため。
    """
    red = img[:, :, 2].astype(np.float32)
    centers = {}
    strengths = {}
    h, w = mask.shape
    for y in range(h):
        xs = np.where(mask[y] > 0)[0]
        if len(xs) == 0:
            continue
        gaps = np.where(np.diff(xs) > 4)[0]
        clusters = np.split(xs, gaps + 1)
        clusters = [c for c in clusters if len(c) > 0]
        if len(clusters) == 0:
            continue

        if ref_x is not None and y in ref_x:
            target = ref_x[y]
            best_cluster = min(clusters, key=lambda c: abs(np.mean(c) - target))
        else:
            best_cluster = max(clusters, key=lambda c: np.sum(red[y, c]))

        values = red[y, best_cluster]
        denominator = np.sum(values)
        if denominator <= 0:
            x = float(np.mean(best_cluster))
        else:
            x = float(np.sum(best_cluster * values) / denominator)
        centers[y] = x
        strengths[y] = float(np.max(values))
    return centers, strengths


def make_baseline(centers):
    if len(centers) < 20:
        return None
    ys = np.array(sorted(centers.keys()), dtype=np.float64)
    xs = np.array([centers[int(y)] for y in ys], dtype=np.float64)
    degree = min(BASELINE_DEGREE, len(xs) - 1)
    coeff = np.polyfit(ys, xs, degree)
    predicted = np.polyval(coeff, ys)
    residual = np.abs(xs - predicted)
    inlier_limit = DEVIATION_THRESHOLD
    inliers = residual <= inlier_limit
    if np.sum(inliers) < max(10, len(xs) * 0.3):
        limit = np.percentile(residual, 80)
        inliers = residual <= limit
    if np.sum(inliers) >= degree + 1:
        coeff = np.polyfit(ys[inliers], xs[inliers], degree)
    return coeff


def baseline_x(coeff, y):
    return float(np.polyval(coeff, y))


def detect_grooves(img, mask, centers, strengths, coeff):
    h, w = mask.shape
    red = img[:, :, 2]
    groove_points = []

    # 靴底が実際に写っている行の範囲だけを対象にする。
    # 範囲外（靴の外側で、そもそもレーザーが何にも当たっていない場所）
    # まで基準線を伸ばして判定すると，そこも「検出できない＝弱い＝溝」
    # と誤判定してしまうため。
    if len(centers) == 0:
        return groove_points
    y_min = min(centers.keys())
    y_max = max(centers.keys())

    for y in range(y_min, y_max + 1):
        bx = baseline_x(coeff, y)
        if bx < 0 or bx >= w:
            continue
        actual_x = centers.get(y, None)
        x0 = max(0, int(round(bx)) - 3)
        x1 = min(w, int(round(bx)) + 4)
        local_red = red[y, x0:x1]
        if len(local_red) == 0:
            red_strength = 0
        else:
            red_strength = int(np.max(local_red))
        weak_red = red_strength < RED_WEAK_THRESHOLD
        if actual_x is not None:
            deviation = abs(actual_x - bx)
            shifted = deviation >= DEVIATION_THRESHOLD
            if shifted or weak_red:
                groove_points.append((int(round(actual_x)), int(y)))
        elif weak_red:
            groove_points.append((int(round(bx)), int(y)))
    return groove_points


def save_image(path, img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    PILImage.fromarray(rgb).save(path)


files = []
for fname in os.listdir(IMAGE_DIR):
    m = re.fullmatch(r"T(\d+)_P(\d+)\.png", fname, re.IGNORECASE)
    if not m:
        continue
    tilt = int(m.group(1))
    pan = int(m.group(2))

    if pan == FIXED_PAN_FOR_TILT_SCAN:
        scan_type = "tilt"
    elif tilt == FIXED_TILT_FOR_PAN_SCAN:
        scan_type = "pan"
    else:
        continue

    files.append((tilt, pan, fname, scan_type))
files.sort()

print(f"対象画像: {len(files)}枚")

first_img = load_image(os.path.join(IMAGE_DIR, files[0][2]))
h, w = first_img.shape[:2]
mapping = np.zeros((h, w, 3), dtype=np.uint8)

total_groove = 0
for index, (tilt, pan, fname, scan_type) in enumerate(files, start=1):
    print(f"[{index}/{len(files)}] {fname} ({scan_type}スキャン)")
    path = os.path.join(IMAGE_DIR, fname)
    img = load_image(path)
    if img is None:
        continue

    # Panスキャンは，撮影画像上でレーザーが横方向に伸びる（縦線を消し，
    # 横線を残したい）ため，画像を転置（行と列を入れ替え）してから
    # Tiltスキャン用の処理（縦線を残す・横線を消す）にそのまま通す。
    # 検出後の座標は，最後にx,yを入れ替えて元の向きに戻す。
    if scan_type == "pan":
        img = cv2.transpose(img)

    # 赤さの強度判定も含め，明るさ強調した画像を一貫して使用する
    img = cv2.convertScaleAbs(img, alpha=2.0, beta=30)
    red_mask = make_red_mask(img)
    vertical_mask, removed_count = remove_horizontal_lines(red_mask)
    stage1 = np.zeros_like(img)
    stage1[vertical_mask > 0] = (0, 255, 0)
    save_image(os.path.join(STAGE1_DIR, fname), stage1 if scan_type == "tilt" else cv2.transpose(stage1))
    print(f"1. 横線排除: Hough線 {removed_count}本を除去, mask px={int((vertical_mask>0).sum())}")

    centers, strengths = get_row_centers(vertical_mask, img)
    coeff = make_baseline(centers)
    if coeff is None:
        print("2. 基準線作成失敗")
        continue
    stage2 = stage1.copy()
    y_min, y_max = min(centers.keys()), max(centers.keys())
    for y in range(y_min, y_max + 1):
        x = int(round(baseline_x(coeff, y)))
        if 0 <= x < w:
            cv2.circle(stage2, (x, y), 1, (255, 0, 0), -1)
    save_image(os.path.join(STAGE2_DIR, fname), stage2 if scan_type == "tilt" else cv2.transpose(stage2))
    print(f"2. 基準線作成: {len(centers)}行")

    groove_points = detect_grooves(img, vertical_mask, centers, strengths, coeff)
    stage3 = stage2.copy()
    for x, y in groove_points:
        cv2.circle(stage3, (x, y), 2, (0, 0, 255), -1)
    save_image(os.path.join(STAGE3_DIR, fname), stage3 if scan_type == "tilt" else cv2.transpose(stage3))
    print(f"3. 溝候補: {len(groove_points)}点")

    # Panスキャンで検出した点は，転置画像上の座標（x,yが入れ替わっている）
    # なので，共通のマッピングキャンバスに重ねる前にx,yを入れ替えて戻す。
    if scan_type == "pan":
        groove_points = [(y, x) for x, y in groove_points]

    for x, y in groove_points:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(mapping, (x, y), MAP_POINT_RADIUS, (0, 255, 0), -1)
    total_groove += len(groove_points)

save_image(os.path.join(STAGE4_DIR, "groove_mapping.png"), mapping)
print(f"溝候補総数: {total_groove}点")