import cv2
import mediapipe as mp
import math
import time

# --- 1. SETUP ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(model_complexity=0, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

board = [0] * 9  # 0: empty, 1: X, 2: O
current_player = 1
last_click_time = 0
game_over = False

cap = cv2.VideoCapture(0)

def check_winner(b):
    wins = [[0,1,2], [3,4,5], [6,7,8], [0,3,6], [1,4,7], [2,5,8], [0,4,8], [2,4,6]]
    for w in wins:
        if b[w[0]] == b[w[1]] == b[w[2]] != 0:
            return b[w[0]]
    return 0

while True:
    success, img = cap.read()
    if not success: break
    
    img = cv2.flip(img, 1)
    h, w, c = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # --- 2. DRAW THE GRID ---
    for i in range(1, 3):
        cv2.line(img, (i * w // 3, 0), (i * w // 3, h), (255, 255, 255), 2)
        cv2.line(img, (0, i * h // 3), (w, i * h // 3), (255, 255, 255), 2)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = [[int(lm.x * w), int(lm.y * h)] for lm in handLms.landmark]

            if len(lmList) >= 21:
                x8, y8 = lmList[8] # Index
                x4, y4 = lmList[4] # Thumb

                col = max(0, min(x8 // (w // 3), 2))
                row = max(0, min(y8 // (h // 3), 2))
                idx = int(row * 3 + col)

                # Visual Feedback: Green box on current square
                if not game_over:
                    cv2.rectangle(img, (col*w//3, row*h//3), ((col+1)*w//3, (row+1)*h//3), (0, 255, 0), 2)

                # Pinch to Click
                dist = math.hypot(x8 - x4, y8 - y4)
                if dist < 45 and (time.time() - last_click_time) > 1 and not game_over:
                    if board[idx] == 0:
                        board[idx] = current_player
                        if check_winner(board) or 0 not in board:
                            game_over = True
                        current_player = 2 if current_player == 1 else 1
                        last_click_time = time.time()

                mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    # --- 3. DRAW MARKS (X and O) ---
    for i, mark in enumerate(board):
        r, c = i // 3, i % 3
        # Calculate cell center and padding
        cx, cy = c * w // 3 + w // 6, r * h // 3 + h // 6
        offset = 40 
        
        if mark == 1: # Draw RED CROSS (X)
            cv2.line(img, (cx - offset, cy - offset), (cx + offset, cy + offset), (0, 0, 255), 10)
            cv2.line(img, (cx + offset, cy - offset), (cx - offset, cy + offset), (0, 0, 255), 10)
        elif mark == 2: # Draw BLUE CIRCLE (O)
            cv2.circle(img, (cx, cy), 45, (255, 0, 0), 10)

    # --- 4. GAME OVER & RESTART BUTTON ---
    if game_over:
        # Create a semi-transparent overlay
        overlay = img.copy()
        cv2.rectangle(overlay, (w//4, h//3), (3*w//4, 2*h//3), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
        
        winner = check_winner(board)
        txt = "DRAW!" if winner == 0 else ("X WINS!" if winner == 1 else "O WINS!")
        color = (0, 255, 0) if winner != 0 else (255, 255, 255)
        
        cv2.putText(img, txt, (w//2 - 100, h//2), cv2.FONT_HERSHEY_DUPLEX, 1.5, color, 3)
        cv2.putText(img, "Press 'R' to Try Again", (w//2 - 140, h//2 + 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Tic-Tac-Toe: X vs O", img)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('r'): # Reset Logic
        board = [0] * 9
        game_over = False
        current_player = 1

cap.release()
cv2.destroyAllWindows()