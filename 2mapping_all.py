import cv2
import numpy as np
import os
import re
from PIL import Image as PILImage

BASE_DIR = r"C:\Users\siro1\k22057nk\研究\line-laser-shoe-sole"
IMAGE_DIR = os.path.join(BASE_DIR, "image")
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
DEVIATION_THRESHOLD = 1.5   # 溝とみなすずれ量(px)。実測で溝のずれは1.5〜3px程度
BASELINE_INLIER = 8         # 基準線フィット時の外れ値判定(px)
MAX_DEVIATION = 15          # これ以上のずれは交点付近の追跡ミスとみなして無視
MIN_SHIFT_RUN = 4           # ずれが連続この点数以上続いたときだけ溝とみなす(ノイズ除去)
DEV_COLOR_RANGE = 4.0       # ずれ量マップの色の上限(px)
MAX_LINE_WIDTH = 14         # 1行(列)の線の太さがこれを超えたら交点の光の塊とみなして使わない
MIN_LINE_POINTS = 60        # 線がこれより短いフレームは靴底に乗っていないとみなしてスキップ
EDGE_MARGIN = 6             # 線の両端(靴底の縁)の数点は判定しない
LOCAL_WINDOW = 41           # 局所基準線の窓幅(px)。溝の幅(10〜15px)より十分広く、靴底の反りより狭く
RED_WEAK_THRESHOLD = 100
BASELINE_DEGREE = 2
MAP_POINT_RADIUS = 2
ROI = (100, 140, 505, 305)  # x0, y0, x1, y1 靴底の範囲(image フォルダの最新セット用)
# 旧セット(image3)用: (140, 165, 490, 340)

# Tiltスキャン：Pan角をこの値に固定して撮影
FIXED_PAN_FOR_TILT_SCAN = 90
# Panスキャン：Tilt角をこの値に固定して撮影
# ※実際の撮影条件に合わせて調整すること
FIXED_TILT_FOR_PAN_SCAN = 90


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
        for line in np.asarray(lines).reshape(-1,4):
            x1, y1, x2, y2 = line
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


def remove_vertical_lines(mask):
    """
    remove_horizontal_linesと対になる関数。
    Panスキャンでは縦線（クロスラインレーザーのTilt側の線）が
    不要になるため，縦に近い角度の線分を除去し，横線を残す。
    """
    result = mask.copy()
    lines = cv2.HoughLinesP(mask, rho=1, theta=np.pi / 180, threshold=HOUGH_THRESHOLD, minLineLength=MIN_LINE_LENGTH, maxLineGap=MAX_LINE_GAP)
    removed = 0
    if lines is not None:
        for line in np.asarray(lines).reshape(-1,4):
            x1, y1, x2, y2 = line
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # 縦に近い角度（90度付近）を縦線とみなす
            abs_angle = abs(angle)
            vertical_angle = abs(90 - abs_angle)
            if vertical_angle <= HORIZONTAL_ANGLE_MAX:  # ±30度の範囲を流用
                cv2.line(result, (x1, y1), (x2, y2), 0, LINE_REMOVE_THICKNESS)
                removed += 1
    # remove_horizontal_linesの「高さが低い破片を除去」と対称に，
    # ここでは「幅が狭い（縦に長い）破片」を縦線の消し残しとみなして除去する
    n, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
    cleaned = np.zeros_like(result)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_WIDTH] >= MIN_FRAGMENT_HEIGHT:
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

        clusters = [c for c in clusters if len(c) <= MAX_LINE_WIDTH]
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


def get_col_centers(mask, img, ref_y=None):
    """
    get_row_centersと対になる関数。Panスキャンでは横線の位置を
    追いたいので，行ではなく列（x）ごとにレーザー中心のyを求める。
    戻り値の centers は {x: y} の形式になる。
    """
    red = img[:, :, 2].astype(np.float32)
    centers = {}
    strengths = {}
    h, w = mask.shape
    for x in range(w):
        ys = np.where(mask[:, x] > 0)[0]
        if len(ys) == 0:
            continue
        gaps = np.where(np.diff(ys) > 4)[0]
        clusters = np.split(ys, gaps + 1)
        clusters = [c for c in clusters if len(c) > 0]
        if len(clusters) == 0:
            continue

        clusters = [c for c in clusters if len(c) <= MAX_LINE_WIDTH]
        if len(clusters) == 0:
            continue

        if ref_y is not None and x in ref_y:
            target = ref_y[x]
            best_cluster = min(clusters, key=lambda c: abs(np.mean(c) - target))
        else:
            best_cluster = max(clusters, key=lambda c: np.sum(red[c, x]))

        values = red[best_cluster, x]
        denominator = np.sum(values)
        if denominator <= 0:
            y = float(np.mean(best_cluster))
        else:
            y = float(np.sum(best_cluster * values) / denominator)
        centers[x] = y
        strengths[x] = float(np.max(values))
    return centers, strengths


def make_baseline(centers):
    if len(centers) < MIN_LINE_POINTS:
        return None
    ys = np.array(sorted(centers.keys()), dtype=np.float64)
    xs = np.array([centers[int(y)] for y in ys], dtype=np.float64)
    degree = min(BASELINE_DEGREE, len(xs) - 1)
    coeff = np.polyfit(ys, xs, degree)
    predicted = np.polyval(coeff, ys)
    residual = np.abs(xs - predicted)
    inlier_limit = BASELINE_INLIER
    inliers = residual <= inlier_limit
    if np.sum(inliers) < max(10, len(xs) * 0.3):
        limit = np.percentile(residual, 80)
        inliers = residual <= limit
    if np.sum(inliers) >= degree + 1:
        coeff = np.polyfit(ys[inliers], xs[inliers], degree)
    return coeff


def baseline_x(coeff, y):
    if callable(coeff):
        return float(coeff(y))
    return float(np.polyval(coeff, y))


def local_baseline(centers, coeff):
    # 2次式だけでは靴底の端の反り(ゆるい曲がり)が残り、溝と誤判定される。
    # 2次式からの残差を窓幅 LOCAL_WINDOW の移動中央値でならし、それを基準線に足す。
    # 溝のような細いこぶは中央値に吸収されないので、基準線からのずれとして残る。
    ks = np.array(sorted(centers.keys()), dtype=np.float64)
    vs = np.array([centers[int(k)] for k in ks])
    res = vs - np.polyval(coeff, ks)
    half = LOCAL_WINDOW // 2
    smooth = np.array([np.median(res[(ks >= k - half) & (ks <= k + half)]) for k in ks])
    return lambda y: np.polyval(coeff, y) + np.interp(y, ks, smooth)


MAX_GAP_RUN = 40
def keep_short_runs(pts, axis):
    # pts: 走査方向に並んだ点。連続している区間が MAX_GAP_RUN 以下のものだけ残す
    out, run = [], []
    key = (lambda p: p[1]) if axis == 1 else (lambda p: p[0])
    for p in pts:
        if run and key(p) - key(run[-1]) > 1:
            if len(run) <= MAX_GAP_RUN: out += run
            run = []
        run.append(p)
    if run and len(run) <= MAX_GAP_RUN: out += run
    return out


def keep_long_runs(pts, axis, min_run=MIN_SHIFT_RUN):
    # keep_short_runsの逆。連続区間が min_run 以上のものだけ残す(単発ノイズを除去)
    out, run = [], []
    key = (lambda p: p[1]) if axis == 1 else (lambda p: p[0])
    for p in pts:
        if run and key(p) - key(run[-1]) > 2:
            if len(run) >= min_run: out += run
            run = []
        run.append(p)
    if run and len(run) >= min_run: out += run
    return out


def detect_grooves(img, mask, centers, strengths, coeff):
    h, w = mask.shape
    red = img[:, :, 2]
    groove_points = []
    shift_pts = []
    gap_pts = []

    # 靴底が実際に写っている行の範囲だけを対象にする。
    # 範囲外（靴の外側で、そもそもレーザーが何にも当たっていない場所）
    # まで基準線を伸ばして判定すると，そこも「検出できない＝弱い＝溝」
    # と誤判定してしまうため。
    if len(centers) == 0:
        return groove_points
    y_min = min(centers.keys()) + EDGE_MARGIN
    y_max = max(centers.keys()) - EDGE_MARGIN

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
            if deviation >= MAX_DEVIATION:
                continue
            if deviation >= DEVIATION_THRESHOLD:
                shift_pts.append((int(round(actual_x)), int(y)))
            elif weak_red:
                groove_points.append((int(round(actual_x)), int(y)))
        elif weak_red:
            gap_pts.append((int(round(bx)), int(y)))
    return groove_points + keep_long_runs(shift_pts, 1) + keep_short_runs(gap_pts, 1)


def detect_grooves_colwise(img, mask, centers, strengths, coeff):
    """
    detect_groovesと対になる関数。centers/strengthsがget_col_centers
    の出力（{x: y}形式）であることを前提に，列ごとに判定する。
    """
    h, w = mask.shape
    red = img[:, :, 2]
    groove_points = []
    shift_pts = []
    gap_pts = []

    if len(centers) == 0:
        return groove_points
    x_min = min(centers.keys()) + EDGE_MARGIN
    x_max = max(centers.keys()) - EDGE_MARGIN

    for x in range(x_min, x_max + 1):
        by = baseline_x(coeff, x)
        if by < 0 or by >= h:
            continue
        actual_y = centers.get(x, None)
        y0 = max(0, int(round(by)) - 3)
        y1 = min(h, int(round(by)) + 4)
        local_red = red[y0:y1, x]
        if len(local_red) == 0:
            red_strength = 0
        else:
            red_strength = int(np.max(local_red))
        weak_red = red_strength < RED_WEAK_THRESHOLD
        if actual_y is not None:
            deviation = abs(actual_y - by)
            if deviation >= MAX_DEVIATION:
                continue
            if deviation >= DEVIATION_THRESHOLD:
                shift_pts.append((int(x), int(round(actual_y))))
            elif weak_red:
                groove_points.append((int(x), int(round(actual_y))))
        elif weak_red:
            gap_pts.append((int(x), int(round(by))))
    return groove_points + keep_long_runs(shift_pts, 0) + keep_short_runs(gap_pts, 0)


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
# ずれ量マップ: 線の全点を「基準線からのずれ量」で色付けして重ねる
dev_sum = np.zeros((h, w), dtype=np.float32)
dev_cnt = np.zeros((h, w), dtype=np.float32)

total_groove = 0
for index, (tilt, pan, fname, scan_type) in enumerate(files, start=1):
    print(f"[{index}/{len(files)}] {fname} ({scan_type}スキャン)")
    path = os.path.join(IMAGE_DIR, fname)
    img = load_image(path)
    if img is None:
        continue

    # 赤さの強度判定も含め，明るさ強調した画像を一貫して使用する
    img = cv2.convertScaleAbs(img, alpha=2.0, beta=30)
    red_mask = make_red_mask(img)
    roi = np.zeros_like(red_mask); roi[ROI[1]:ROI[3], ROI[0]:ROI[2]] = 255
    red_mask = cv2.bitwise_and(red_mask, roi)

    if scan_type == "tilt":
        # Tiltスキャン：縦線（Tilt側の線）を残し，横線を除去する
        line_mask, removed_count = remove_horizontal_lines(red_mask)
    else:
        # Panスキャン：横線（Pan側の線）を残し，縦線を除去する
        line_mask, removed_count = remove_vertical_lines(red_mask)

    stage1 = np.zeros_like(img)
    stage1[line_mask > 0] = (0, 255, 0)
    save_image(os.path.join(STAGE1_DIR, fname), stage1)
    label = "横線排除" if scan_type == "tilt" else "縦線排除"
    print(f"1. {label}: Hough線 {removed_count}本を除去, mask px={int((line_mask>0).sum())}")

    if scan_type == "tilt":
        centers, strengths = get_row_centers(line_mask, img)
    else:
        centers, strengths = get_col_centers(line_mask, img)
    coeff = make_baseline(centers)
    if coeff is None:
        print("2. 基準線作成失敗")
        continue
    coeff = local_baseline(centers, coeff)
    stage2 = stage1.copy()
    k_min, k_max = min(centers.keys()), max(centers.keys())
    for k in range(k_min, k_max + 1):
        v = int(round(baseline_x(coeff, k)))
        if scan_type == "tilt":
            if 0 <= v < w:
                cv2.circle(stage2, (v, k), 1, (255, 0, 0), -1)
        else:
            if 0 <= v < h:
                cv2.circle(stage2, (k, v), 1, (255, 0, 0), -1)
    save_image(os.path.join(STAGE2_DIR, fname), stage2)
    print(f"2. 基準線作成: {len(centers)}点")

    if scan_type == "tilt":
        groove_points = detect_grooves(img, line_mask, centers, strengths, coeff)
    else:
        groove_points = detect_grooves_colwise(img, line_mask, centers, strengths, coeff)
    stage3 = stage2.copy()
    for x, y in groove_points:
        cv2.circle(stage3, (x, y), 2, (0, 0, 255), -1)
    save_image(os.path.join(STAGE3_DIR, fname), stage3)
    print(f"3. 溝候補: {len(groove_points)}点")

    for k, v in centers.items():
        d = abs(v - baseline_x(coeff, k))
        if d >= MAX_DEVIATION:
            continue
        x, y = (int(round(v)), k) if scan_type == "tilt" else (k, int(round(v)))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(dev_sum, (x, y), MAP_POINT_RADIUS, float(d), -1)
            cv2.circle(dev_cnt, (x, y), MAP_POINT_RADIUS, 1.0, -1)

    for x, y in groove_points:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(mapping, (x, y), MAP_POINT_RADIUS, (0, 255, 0), -1)
    total_groove += len(groove_points)

save_image(os.path.join(STAGE4_DIR, "groove_mapping.png"), mapping)

# ずれ量マップ(黒=線なし、青→赤でずれ大)。背景に撮影画像を薄く重ねる
dev = np.divide(dev_sum, dev_cnt, out=np.zeros_like(dev_sum), where=dev_cnt > 0)
dev_u8 = np.clip(dev / DEV_COLOR_RANGE * 255, 0, 255).astype(np.uint8)
dev_color = cv2.applyColorMap(dev_u8, cv2.COLORMAP_JET)
bg_path = os.path.join(IMAGE_DIR, "background.png")
bg = load_image(bg_path) if os.path.exists(bg_path) else None
canvas = (bg // 3) if bg is not None and bg.shape[:2] == (h, w) else np.zeros((h, w, 3), np.uint8)
canvas[dev_cnt > 0] = dev_color[dev_cnt > 0]
cv2.rectangle(canvas, (ROI[0], ROI[1]), (ROI[2], ROI[3]), (255, 255, 255), 1)
save_image(os.path.join(STAGE4_DIR, "deviation_mapping.png"), canvas)
print(f"溝候補総数: {total_groove}点")