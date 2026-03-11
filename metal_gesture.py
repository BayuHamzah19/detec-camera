import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

# ====== Warna & Font ======
COLOR_ACTIVE = (0, 255, 180)
COLOR_INACTIVE = (0, 80, 255)
FONT = cv2.FONT_HERSHEY_COMPLEX

# ====== Fungsi Deteksi Jari ======
def finger_status(lm):
    def open_finger(t, p): return lm[t].y < lm[p].y
    thumb = lm[4].x < lm[3].x
    index = open_finger(8, 6)
    middle = open_finger(12, 10)
    ring = open_finger(16, 14)
    pinky = open_finger(20, 18)
    return thumb, index, middle, ring, pinky

# ====== Gesture Logic ======
def detect_gesture(lm):
    thumb, index, middle, ring, pinky = finger_status(lm)

    # ===== Gesture Kombinasi Umum =====
    if all([thumb, index, middle, ring, pinky]):
        return "HELLO 👋"
    elif not any([thumb, index, middle, ring, pinky]):
        return "FIST ✊"
    elif thumb and not index and not middle and not ring and not pinky:
        return "LIKE 👍"
    elif not thumb and index and not middle and not ring and not pinky:
        return "ONE ☝️"
    elif not thumb and index and middle and not ring and not pinky:
        return "PEACE ✌️"
    elif index and pinky and not middle and not ring and not thumb:
        return "METAL 🤘"
    elif thumb and index and not middle and not ring and not pinky:
        # ini kita ubah agar bisa deteksi L biasa dan L terbalik
        thumb_tip = lm[4]
        index_tip = lm[8]
        dx = abs(index_tip.x - thumb_tip.x)
        dy = abs(index_tip.y - thumb_tip.y)

        # Jika posisi jempol dan telunjuk hampir tegak lurus
        if 0.25 < dx/dy < 1.5:
            # jika jempol di bawah telunjuk → L normal (RRQ)
            if thumb_tip.y > index_tip.y:
                return "RRQ 🔥"
            # jika jempol di atas telunjuk → L kebalik (angka 7)
            else:
                return "EVOS 🐯"  # bisa kamu ganti, misal "ANGKA 7 ✋"
        return "L GESTURE ✋"

    elif thumb and index and middle and not ring and not pinky:
        return "OKAY 👌"
    elif thumb and index and not middle and ring and pinky:
        return "SPIDERMAN 🕷️"
    elif thumb and not index and not middle and ring and pinky:
        return "CALL ME 🤙"
    elif not thumb and index and middle and ring and pinky:
        return "FOUR ✋"
    elif not thumb and index and middle and ring and not pinky:
        return "THREE ✋"
    elif thumb and not index and middle and not ring and not pinky:
        return "GUN 🔫"
    elif thumb and index and middle and ring and pinky and lm[8].y < lm[4].y:
        return "STOP 🖐️"
    else:
        return "TIDAK TERDETEKSI"

# ====== Main Loop ======
with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7) as hands:

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture_text = "TIDAK TERDETEKSI"
        color = COLOR_INACTIVE

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 100, 255), thickness=2)
                )

                lm = hand_landmarks.landmark
                gesture_text = detect_gesture(lm)
                color = COLOR_ACTIVE

        # ===== UI Modern =====
        overlay = frame.copy()
        h, w, _ = frame.shape

        cv2.rectangle(overlay, (0, h - 120), (w, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        text_size = cv2.getTextSize(gesture_text, FONT, 1.3, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40

        cv2.putText(frame, gesture_text, (text_x + 3, text_y + 3),
                    FONT, 1.3, (0, 0, 0), 6)
        cv2.putText(frame, gesture_text, (text_x, text_y),
                    FONT, 1.3, color, 3)

        # Header
        cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)
        cv2.putText(frame, "",
                    (25, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 230, 180), 2)
        cv2.line(frame, (20, 60), (w - 20, 60), (255, 230, 180), 2)

        cv2.imshow("Hazett", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
