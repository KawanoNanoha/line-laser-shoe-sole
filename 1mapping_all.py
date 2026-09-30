import cv2
import numpy as np
import os
import re
from PIL import Image as PILImage

# ============================================================
# ラインレーザー靴底溝検出
#
# 1. 横線排除
# 2. 縦の基準線を作成
# 3. 基準線からのずれ / 赤色の弱さから溝候補を検出
# 4. 全画像の溝候補を1枚にマッピング
#
# 対象: image フォルダ内の Txxx_P130.png
# ============================================================

BASE_DIR = r"C:\Users\siro1\k22057nk\研究\line-laser-shoe-sole"
IMAGE_DIR = os.path.join(BASE_DIR, "image3")
RESULT_DIR = os.path.join(BASE_DIR, "result3")

STAGE1_DIR = os.path.join(RESULT_DIR, "01_horizontal_removed")
STAGE2_DIR = os.path.join(RESULT_DIR, "02_baseline")
STAGE3_DIR = os.path.join(RESULT_DIR, "03_groove")
STAGE4_DIR = os.path.join(RESULT_DIR, "04_mapping")

for d in [STAGE1_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# パラメータ
# ============================================================

# 赤色抽出
H1_LOW = 0
H1_HIGH = 15
H2_LOW = 150
H2_HIGH = 180
S_MIN = 20
V_MIN = 20

# 横線判定
# -30～30度を横線として除去
HORIZONTAL_ANGLE_MIN = -30
HORIZONTAL_ANGLE_MAX = 30
HOUGH_THRESHOLD = 20
MIN_LINE_LENGTH = 20
MAX_LINE_GAP = 10
LINE_REMOVE_THICKNESS = 7

# 基準線
# 1行につきこの範囲内の赤色領域を候補として探す
SEARCH_MARGIN = 35

# 基準線からこの画素以上ずれたら溝候補
DEVIATION_THRESHOLD = 6

# 赤色がこの値より弱ければ溝候補
# 0～255。大きくすると厳しくなる
RED_WEAK_THRESHOLD = 100

# 基準線の多項式次数
BASELINE_DEGREE = 2

# マッピング点の大きさ
MAP_POINT_RADIUS = 2


# ============================================================
# 画像読み込み
# ============================================================

def load_image(path):
    """
    日本語を含むWindowsパスでも読み込めるようにPILを使用
    """
    try:
        rgb = np.array(PILImage.open(path).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"画像読み込み失敗: {path}")
        print(f"  {e}")
        return None


# ============================================================
# 赤色マスク
# ============================================================

def make_red_mask(img):
    """
    各行ごとに赤みが最大のピクセル付近だけを残し、
    最初から細い線としてマスクを作る。
    塊にならないので、後段のHough横線除去が
    誤って穴を開けることも起きにくくなる。
    """
    b, g, r = cv2.split(img.astype(np.int16))
    redness = r - np.maximum(g, b)
    redness = np.clip(redness, 0, 255).astype(np.uint8)

    h, w = redness.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # 画像全体のノイズレベルから最低限の閾値を決める
    otsu_val, _ = cv2.threshold(
        redness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    floor = max(40, int(otsu_val * 0.6))

    PEAK_WIDTH = 2  # ピーク中心から左右何pxを残すか(線の太さを決める)

    for y in range(h):
        row = redness[y]
        x_peak = int(np.argmax(row))
        peak_val = row[x_peak]

        # この行にレーザーらしきものが写っていない
        if peak_val < floor:
            continue

        x0 = max(0, x_peak - PEAK_WIDTH)
        x1 = min(w, x_peak + PEAK_WIDTH + 1)
        mask[y, x0:x1] = 255

    return mask

# ============================================================
# 1. 横線排除
# ============================================================

def remove_horizontal_lines(mask):
    """
    横線のみをできるだけ除去し、
    縦方向のレーザーを残す。
    """

    result = mask.copy()

    # ========================================================
    # ① HoughLinesPによる横線除去
    # ========================================================

    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP
    )

    removed = 0

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line[0]

            angle = np.degrees(
                np.arctan2(y2 - y1, x2 - x1)
            )

            # 水平に近い線だけ除去
            abs_angle = abs(angle)

            if abs_angle > 90:
                horizontal_angle = 180 - abs_angle
            else:
                horizontal_angle = abs_angle

            # if horizontal_angle <= 20:

            #     cv2.line(
            #         result,
            #         (x1, y1),
            #         (x2, y2),
            #         0,
            #         LINE_REMOVE_THICKNESS
            #     )

            #     removed += 1

            # ここを定数化 & 閾値を緩めに
            if horizontal_angle <= HORIZONTAL_ANGLE_MAX:
                cv2.line(result, (x1, y1), (x2, y2), 0, LINE_REMOVE_THICKNESS)
                removed += 1

    # ========================================================
    # ② 横長の成分だけ除去
    # ========================================================

    num_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(
            result,
            connectivity=8
        )

    filtered = np.zeros_like(result)

    for i in range(1, num_labels):

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # 小さすぎる点だけ除去
        if area < 5:
            continue

        # 明らかな横長成分だけ除去
        if width >= height * 2.0:
            continue

        # 追加: 縦方向の広がりが小さい成分も横線とみなして除去
        # (縦のレーザー線は基本的に画像の高さ方向にある程度伸びるはず)
        if height < mask.shape[0] * 0.03:  # 画像高さの3%未満なら除去
            continue

        # それ以外は残す
        filtered[labels == i] = 255

    # ========================================================
    # ③ ここでは縦方向のOPEN処理をしない
    #
    # → レーザーを消しすぎないため
    # ========================================================

    return filtered, removed


# ============================================================
# マスクから各行のレーザー位置を取得
# ============================================================

def get_row_centers(mask, img, ref_x=None):
    """
    各yについて、赤色領域の中心xを取得する。
    同じ行に複数の赤領域がある場合は、赤チャンネルの
    合計が最大のクラスタを使用する。
    """
    red = img[:, :, 2].astype(np.float32)

    centers = {}
    strengths = {}

    h, w = mask.shape

    for y in range(h):
        xs = np.where(mask[y] > 0)[0]

        if len(xs) == 0:
            continue

        # 近いx同士をクラスタ化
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

        # 赤の強さで重み付けした中心
        denominator = np.sum(values)

        if denominator <= 0:
            x = float(np.mean(best_cluster))
        else:
            x = float(np.sum(best_cluster * values) / denominator)

        centers[y] = x
        strengths[y] = float(np.max(values))

    return centers, strengths


# ============================================================
# 2. 縦の基準線を作成
# ============================================================
def remove_isolated_centers(centers, min_neighbors=5, window=15):
    """
    近くに十分な数の仲間がいない孤立点を除去する。
    レーザー線は連続して存在するはずなので、
    周囲windowピクセル以内に十分な点数がない行はノイズとみなす。
    """
    if len(centers) == 0:
        return centers

    ys = sorted(centers.keys())
    ys_arr = np.array(ys)

    filtered = {}
    for y in ys:
        # y の前後 window 以内にある行数を数える
        count = np.sum(np.abs(ys_arr - y) <= window)
        if count >= min_neighbors:
            filtered[y] = centers[y]

    return filtered

def keep_largest_segment(centers, max_gap=20):
    """
    y方向で連続した点の集合(セグメント)に分割し、
    最も点数が多いセグメントだけを残す。
    離れた場所にある小さなノイズの塊を、
    本体の線と区別して確実に除去する。
    """
    if len(centers) == 0:
        return centers

    ys = sorted(centers.keys())

    segments = []
    current = [ys[0]]

    for y in ys[1:]:
        if y - current[-1] <= max_gap:
            current.append(y)
        else:
            segments.append(current)
            current = [y]
    segments.append(current)

    # 最も点数が多いセグメントを本体とみなす
    best_segment = max(segments, key=len)

    return {y: centers[y] for y in best_segment}

def make_baseline(centers):
    """
    検出されたレーザー中心から基準線を作成する。

    横線などによって一部の中心点が大きく外れていても、
    それらを外れ値として除外して基準線を推定する。

    基準線は直線として推定することで、
    横線に引っ張られて不自然な曲線になることを防ぐ。
    """
    centers = remove_isolated_centers(centers)
    centers = keep_largest_segment(centers)

    if len(centers) < 10:
        return None

    # ------------------------------------------------------------
    # 中心点を配列化
    # ------------------------------------------------------------
    ys = np.array(sorted(centers.keys()), dtype=np.float64)
    xs = np.array(
        [centers[int(y)] for y in ys],
        dtype=np.float64
    )

    # ------------------------------------------------------------
    # ① 最初に直線を推定
    #    x = a*y + b
    # ------------------------------------------------------------
    coeff = np.polyfit(ys, xs, 1)

    # ------------------------------------------------------------
    # ② 直線からの距離を計算
    # ------------------------------------------------------------
    predicted = np.polyval(coeff, ys)
    residual = np.abs(xs - predicted)

    # ------------------------------------------------------------
    # ③ 大きく外れている点を除外
    # ------------------------------------------------------------
    inliers = residual <= DEVIATION_THRESHOLD

    # ------------------------------------------------------------
    # ④ 外れ値を除いた点で再度直線を計算
    # ------------------------------------------------------------
    if np.sum(inliers) >= 10:

        coeff = np.polyfit(
            ys[inliers],
            xs[inliers],
            1
        )

    # ------------------------------------------------------------
    # ⑤ さらに一度だけ外れ値を確認
    # ------------------------------------------------------------
    predicted = np.polyval(coeff, ys)
    residual = np.abs(xs - predicted)

    inliers = residual <= DEVIATION_THRESHOLD

    if np.sum(inliers) >= 10:

        coeff = np.polyfit(
            ys[inliers],
            xs[inliers],
            1
        )

    return coeff

def baseline_x(coeff, y):
    return float(np.polyval(coeff, y))

# ============================================================
# 3. 溝候補検出
# ============================================================

def detect_grooves(img, mask, centers, strengths, coeff):
    """
    溝候補を検出する。

    条件1:
        実際のレーザー中心が基準線から
        DEVIATION_THRESHOLD px以上ずれている

    条件2:
        基準線付近の赤色が弱い
        （レーザーが途切れる / 弱くなる）

    戻り値:
        groove_points = [(x, y), ...]
    """
    h, w = mask.shape
    red = img[:, :, 2]

    groove_points = []

    # 靴底が実際に写っている行の範囲だけを対象にする。
    if len(centers) == 0:
        return groove_points
    y_min = min(centers.keys())
    y_max = max(centers.keys())

    # ------------------------------------------------------------
    # 追加: この画像内での「通常時の赤の強さ」を求め、
    # 絶対値ではなく相対的な弱さで判定する
    # ------------------------------------------------------------
    if len(strengths) > 0:
        median_strength = float(np.median(list(strengths.values())))
    else:
        median_strength = RED_WEAK_THRESHOLD

    WEAK_RATIO = 0.9  # 中央値の何%未満を「弱い」とみなすか
    weak_threshold = max(median_strength * WEAK_RATIO, 20)  # 下限だけ設ける

    for y in range(y_min, y_max + 1):
        bx = baseline_x(coeff, y)

        # 画像外なら無視
        if bx < 0 or bx >= w:
            continue

        actual_x = centers.get(y, None)

        # 基準線付近の赤色強度を確認
        x0 = max(0, int(round(bx)) - 3)
        x1 = min(w, int(round(bx)) + 4)
        local_red = red[y, x0:x1]

        red_strength = int(np.max(local_red)) if len(local_red) else 0

        weak_red = red_strength < weak_threshold

        # 実際に赤線が検出できた場合
        if actual_x is not None:

            # 基準線からのずれ
            deviation = abs(actual_x - bx)

            shifted = deviation >= DEVIATION_THRESHOLD

            if shifted or weak_red:
                groove_points.append(
                    (int(round(actual_x)), int(y))
                )

        # 赤線そのものが検出できない場合
        # → 基準線上を溝候補とする
        elif weak_red:
            groove_points.append(
                (int(round(bx)), int(y))
            )

    return groove_points


# ============================================================
# 画像保存
# ============================================================

def save_image(path, img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    PILImage.fromarray(rgb).save(path)


# ============================================================
# メイン処理
# ============================================================

files = []

for fname in os.listdir(IMAGE_DIR):

    m = re.fullmatch(r"T(\d+)_P(\d+)\.png", fname, re.IGNORECASE)

    if not m:
        continue

    tilt = int(m.group(1))
    pan = int(m.group(2))

    # 現在はTiltスキャンのみ
    if pan != 130:
        continue

    files.append((tilt, pan, fname))

files.sort()

if len(files) == 0:
    print("対象画像がありません。")
    print("Txxx_P130.png が image フォルダにあるか確認してください。")
    exit()

print(f"対象画像: {len(files)}枚")


# ============================================================
# 4. マッピング用キャンバス
# ============================================================

first_img = load_image(os.path.join(IMAGE_DIR, files[0][2]))

if first_img is None:
    exit()

h, w = first_img.shape[:2]

# 黒背景
mapping = np.zeros((h, w, 3), dtype=np.uint8)

# 背景画像を使用したい場合は以下を有効化
background_path = os.path.join(IMAGE_DIR, "background.png")
if os.path.exists(background_path):
    bg = load_image(background_path)

    if bg is not None and bg.shape[:2] == (h, w):
        mapping = bg.copy()
        print("背景画像をマッピング背景として使用")
else:
    print("background.pngなし → 黒背景")


# ============================================================
# 全画像処理
# ============================================================

total_groove = 0

for index, (tilt, pan, fname) in enumerate(files, start=1):

    print()
    print("=" * 60)
    print(f"[{index}/{len(files)}] {fname}")

    path = os.path.join(IMAGE_DIR, fname)
    img = load_image(path)

    if img is None:
        continue

    # --------------------------------------------------------
    # 赤色マスク
    # --------------------------------------------------------
    red_mask = make_red_mask(img)

    # --------------------------------------------------------
    # 1. 横線排除
    # --------------------------------------------------------
    vertical_mask, removed_count = remove_horizontal_lines(red_mask)

    stage1 = np.zeros_like(img)

    # 残ったレーザーを緑色で表示
    stage1[vertical_mask > 0] = (0, 255, 0)

    save_image(
        os.path.join(STAGE1_DIR, fname),
        stage1
    )

    print(f"1. 横線排除: Hough線 {removed_count}本を除去, mask px={int((vertical_mask>0).sum())}")

    # --------------------------------------------------------
    # 各行の縦レーザー位置
    # --------------------------------------------------------
    centers, strengths = get_row_centers(vertical_mask, img)

    # 孤立点(ノイズ)を除去してから以降の処理に使う
    centers = remove_isolated_centers(centers)
    centers = keep_largest_segment(centers)

    # --------------------------------------------------------
    # 2. 基準線
    # --------------------------------------------------------
    coeff = make_baseline(centers)

    if coeff is None:
        print("2. 基準線作成失敗: 検出点不足")

        stage2 = stage1.copy()

        save_image(
            os.path.join(STAGE2_DIR, fname),
            stage2
        )

        # 3, 4は処理できない
        continue

    stage2 = stage1.copy()
    y_min, y_max = min(centers.keys()), max(centers.keys())

    # 基準線を青色で描画
    for y in range(y_min, y_max + 1):
        x = int(round(baseline_x(coeff, y)))

        if 0 <= x < w:
            cv2.circle(
                stage2,
                (x, y),
                1,
                (255, 0, 0),  # BGR: 青
                -1
            )

    save_image(
        os.path.join(STAGE2_DIR, fname),
        stage2
    )

    print(f"2. 基準線作成: {len(centers)}行")

    # --------------------------------------------------------
    # 3. 溝候補検出
    # --------------------------------------------------------
    groove_points = detect_grooves(
        img,
        vertical_mask,
        centers,
        strengths,
        coeff
    )

    stage3 = stage2.copy()

    # 溝候補を赤色で表示
    for x, y in groove_points:

        cv2.circle(
            stage3,
            (x, y),
            2,
            (0, 0, 255),  # BGR: 赤
            -1
        )

    save_image(
        os.path.join(STAGE3_DIR, fname),
        stage3
    )

    print(f"3. 溝候補: {len(groove_points)}点")

    # --------------------------------------------------------
    # 4. マッピング
    # --------------------------------------------------------
    for x, y in groove_points:

        if 0 <= x < w and 0 <= y < h:

            cv2.circle(
                mapping,
                (x, y),
                MAP_POINT_RADIUS,
                (0, 255, 0),  # 緑
                -1
            )

    total_groove += len(groove_points)


# ============================================================
# 4. マップ保存
# ============================================================

mapping_path = os.path.join(
    STAGE4_DIR,
    "groove_mapping.png"
)

save_image(mapping_path, mapping)

print()
print("=" * 60)
print("処理完了")
print(f"処理画像数: {len(files)}枚")
print(f"溝候補総数: {total_groove}点")
print(f"マッピング画像: {mapping_path}")
print("=" * 60)