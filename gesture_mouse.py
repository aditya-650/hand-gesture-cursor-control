import cv2
import mediapipe as mp
import pyautogui
import numpy as np
pyautogui.FAILSAFE = False

screen_width, screen_height = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0
smoothening = 3
frame_reduction = 100

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, c = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            x1 = int(handLms.landmark[8].x * w)
            y1 = int(handLms.landmark[8].y * h)

            x2 = int(handLms.landmark[4].x * w)
            y2 = int(handLms.landmark[4].y * h)

            screen_x = np.interp(x1, (frame_reduction, w - frame_reduction), (0, screen_width))
            screen_y = np.interp(y1, (frame_reduction, h - frame_reduction), (0, screen_height))

            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            distance = np.hypot(x2 - x1, y2 - y1)

            if distance < 20:
                pyautogui.click()

    cv2.imshow("Gesture Mouse", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
