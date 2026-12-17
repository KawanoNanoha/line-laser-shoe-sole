import cv2
import serial
import re
import os
from PIL import Image

# =====================
# 設定
# =====================

base_dir = r"C:\Users\siro1\k22057nk\研究\line-laser-shoe-sole\image"
SERIAL_PORT = "COM3"
BAUDRATE = 9600
CAMERA_INDEX = 0
DISCARD_FRAMES = 4   # 撮影前に捨てる古いフレーム数(カメラ内部のバッファ対策)

os.makedirs(base_dir, exist_ok=True)
print("保存先:", base_dir)


def save_png(path, frame):
    # cv2.imwrite は日本語パスで失敗するので PIL で保存する
    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path)


# =====================
# カメラ
# =====================

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, +10)

ret, frame = cap.read()
if not ret:
    raise SystemExit("カメラから画像を取得できません。CAMERA_INDEX を確認してください。")

print(f"解像度: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

# 最初のフレームを背景として保存
save_png(os.path.join(base_dir, "background.png"), frame)
print("背景画像保存完了")

# =====================
# シリアル通信
# =====================
# シリアルを開くとArduinoがリセットされて走査が始まる。
# カメラより先に開くと最初の数枚が同じ画像になるので、カメラの準備ができてから開く。
ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
ser.reset_input_buffer()

print("起動しました。1周(Tilt→Pan)撮り終えると自動で終了します。途中で止めるときは q。")

saved_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("カメラから画像を取得できませんでした。終了します。")
            break

        # プレビュー表示
        display = frame.copy()
        cv2.putText(display, f"saved: {saved_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("preview", display)

        # Arduino受信
        if ser.in_waiting:
            msg = ser.readline().decode(errors="ignore").strip()
            if msg:
                print(msg)

            # 1周(Tilt→Pan)が終わったら終了する。
            # Arduinoのloop()は走査を繰り返すので、止めないと2周目で上書きされる。
            if "GLOBAL_SCAN_END" in msg:
                print("1周分の撮影が終わりました。")
                break

            m = re.search(r"SHOT:T(\d+):P(\d+)", msg)
            if m:
                tilt = int(m.group(1))
                pan = int(m.group(2))

                # たまった古いフレームを捨て、今の角度の画像を取り直す
                for _ in range(DISCARD_FRAMES):
                    cap.grab()
                ret, shot = cap.read()
                if not ret:
                    print("撮影に失敗しました。終了します。")
                    break

                filename = os.path.join(base_dir, f"T{tilt:03d}_P{pan:03d}.png")
                save_png(filename, shot)
                saved_count += 1
                print(f"保存完了: {filename}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("q が押されたので途中で終了します(Panスキャンが撮れていない可能性があります)。")
            break
finally:
    cap.release()
    ser.close()
    cv2.destroyAllWindows()

print(f"\n終了。合計{saved_count}枚保存。")
