import time
import math
import cv2
import numpy as np
import mss
import keyboard
from yolo26vk import Detector, letterbox
import pyautogui
import random
import tkinter as tk
import threading
from datetime import datetime
import os
from capture import ScreenCapture

# -----------------------------------------
# CONFIG
# -----------------------------------------
SCREEN_W, SCREEN_H = 1920, 1080
CX, CY = SCREEN_W // 2, SCREEN_H // 2 + 40
CONF = 0.5
DEBUG = False
MAX_MISSING = 2
capture = ScreenCapture()
# model = YOLO(r"D:\foxhole-scrap\iteration 5s.pt")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
onnx_path = os.path.join(ROOT, "model", "foxhole-scrap-6.pt")
model = Detector(onnx_path)
# -----------------------------------------
# GRAB SCREEN
# -----------------------------------------

# -----------------------------------------
# DETECT NODE (nearest)
# -----------------------------------------
def box_gap(x1, y1, x2, y2, px, py):
    """Per-axis signed gap from a point to a box; 0 while the point is inside.
    Positive ex = box is to the right, positive ey = box is below."""
    ex = x1 - px if px < x1 else (x2 - px if px > x2 else 0.0)
    ey = y1 - py if py < y1 else (y2 - py if py > y2 else 0.0)
    return ex, ey

def aim_point(x1, y1, x2, y2, px, py, inset=0.3, nudge=60.0):
    """Point on the box to click so the character turns toward the node.

    Clicking the box *center* only works while the whole box is on screen; for
    a node that is partly off-screen (or much bigger than the player) the center
    can be far away or outside the visible frame. The nearest point on the box
    is always the right direction. Pulled `inset` toward the center so the click
    lands on the node body instead of exactly on the bbox edge.
    """
    ax = min(max(px, x1), x2)
    ay = min(max(py, y1), y2)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    if math.hypot(ax - px, ay - py) < 1.0:
        # Player point is already inside the footprint (standing on the node).
        # Nudge a little toward the center so the click is clearly on the node,
        # but stay near the player instead of aiming at a possibly off-screen
        # center.
        dx, dy = cx - px, cy - py
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return px, py
        step = min(nudge, d)
        ax, ay = px + dx / d * step, py + dy / d * step
    else:
        ax += (cx - ax) * inset
        ay += (cy - ay) * inset
    ax = min(max(ax, 0.0), SCREEN_W - 1.0)
    ay = min(max(ay, 0.0), SCREEN_H - 1.0)
    return ax, ay

def get_nearest_node(boxes):
    if not boxes:
        return None

    best = None
    best_dist = float("inf")
    for b in boxes:
        print(b, "box")
        cls = int(b.cls)
        if (cls != 0): continue

        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        ex, ey = box_gap(x1, y1, x2, y2, CX, CY)
        dist = math.hypot(ex, ey)          # 0 once the player point is on the box
        if dist < best_dist:
            best_dist = dist
            best = {
                "bx": (x1 + x2) / 2,
                "by": (y1 + y2) / 2,
                "bw": x2 - x1,
                "xyxy": (x1, y1, x2, y2)
            }
    return best

def detect_node(frame):
    print("Detecting...")
    print(frame.shape)
    print(frame[0][:10])
    results = model.detect(frame, conf=CONF)[0]
    print(results)
    if DEBUG:
        node = get_nearest_node(results.boxes)
        bx, by, bw = node["bx"], node["by"], node["bw"]
        ex, ey = box_gap(*node["xyxy"], CX, CY)
        update_label(f"{int(bx)}, {int(by)} | {int(ex)}, {int(ey)}")
        annotated = results.plot()
        cv2.imshow("YOLO Output", annotated)
        cv2.waitKey(0)
    if len(results.boxes) == 0:
        return None
    return results

# -----------------------------------------
# UTIL
# -----------------------------------------
def press(key):
    keyboard.press(key)

def release(key):
    keyboard.release(key)

def stop_all():
    for k in ["w", "a", "s", "d"]:
        release(k)

def color_match(c, n, r=6):
    return (c[0] > n-r and c[1] > n-r and c[2] > n-r) and (c[0] < n+r and c[1] < n+r and c[2] < n+r)

def is_still_mining():
    c1 = pyautogui.pixel(878, 780)
    c2 = pyautogui.pixel(865, 780)
    return color_match(c1, 252) or color_match(c2, 252)

def update_label(value):
    pass
    # root.after(0, lambda: label.config(text=value))

def remove_item():
    pyautogui.press("tab")
    time.sleep(0.1)
    c = pyautogui.pixel(790, 159)
    while not color_match(c, 253):
        if not running: return
        time.sleep(1)
        pyautogui.press("tab")
        time.sleep(0.1)
        c = pyautogui.pixel(790, 159)   
    time.sleep(0.3)
    for i in range(8):
        col = i%5
        row = i//5
        x = 825+(col*72)
        y = 470 + (row*72)
        c = pyautogui.pixel(x, y)
        c2 = pyautogui.pixel(810 + (col*72), 478 + (row*72))
        if (color_match(c, 253)):
            pyautogui.rightClick(x, y)
            time.sleep(0.03)
            pyautogui.leftClick(x+20, y+40)
            time.sleep(0.1)
        elif (color_match(c2, 253)):    
            pyautogui.rightClick(810 + (col*72), 478 + (row*72))
            time.sleep(0.03)
            pyautogui.leftClick(x+20, y+40)
            time.sleep(0.1)

    time.sleep(0.2)
    pyautogui.press("tab")
    time.sleep(0.2)
    pyautogui.moveTo(960, 530)
    time.sleep(0.5)

def release_wasd():
    release("w")
    release("a")
    release("s")
    release("d")

def axis_dir(err, active, enter, leave):
    """Hysteresis for one axis: start moving past `enter`, stop once inside `leave`.
    Returns (direction, active) where direction is -1, 0 or 1."""
    if not active and abs(err) > enter:
        active = True
    elif active and abs(err) <= leave:
        active = False
    if not active:
        return 0, False
    return (1 if err > 0 else -1), True

# -----------------------------------------
# MAIN LOOP
# -----------------------------------------
running = False
def main():
    global running
    # update_label(f"Starting in 2...")
    # time.sleep(1)
    # update_label(f"Starting in 1...")
    # time.sleep(1)
    # update_label(f"started")
    remove_item()
    print("Searching for node...")

    correct_pos = False
    gather_not_detected_count = 0
    gather_flicker_count = 0
    not_found_count = 0

    hitting_count = 0
    move_x = False   # per-axis hysteresis state
    move_y = False
    node_position = (CX, CY)   # aim point on the node (facing target)
    node_center = (CX, CY)     # bbox center (fallback aim)
    bw = 100                   # last known node width (sweep radius)
    while running:
        # -----------------------------------
        # MINING SECTION
        # -----------------------------------
        print("is mining", is_still_mining())
        if correct_pos:
            now = datetime.now()
            time_string = now.strftime("%Y-%m-%d %H:%M:%S")
            print(time_string)
            release_wasd()
            # Face the node before swinging: put the cursor on the box, give the
            # character a moment to turn, then hold left-click.
            print("test 1")
            pyautogui.moveTo(node_position[0], node_position[1], duration=0.08)
            time.sleep(0.15)
            pyautogui.mouseDown(button='left')
            time.sleep(0.8)
            if not is_still_mining():
                # Click did not connect (stale aim / wrong facing). Retry once
                # on the bbox center before falling back to the wiggle sweep.
                pyautogui.mouseUp(button='left')
                pyautogui.moveTo(node_center[0], node_center[1], duration=0.08)
                time.sleep(0.15)
                pyautogui.mouseDown(button='left')
                time.sleep(0.8)
                temp_key = ["w", "a", "s", "d"][random.randint(0,3)]
                press(temp_key)
                time.sleep(0.3)
                release(temp_key)
            # if not is_still_mining():
            #     pyautogui.mouseDown(button='right')

            #     # Sweep around the *node*, not the screen center, so the wiggle
            #     # actually crosses the node when it is off to one side.
            #     radius = max(40, min(int(bw * 0.5), 120))   # circle size
            #     steps = 10                      # more steps = smoother movement
            #     delay = 0.05                   # movement speed
            #     for i in range(steps):
            #         if not running: return
            #         angle = (1 if gather_flicker_count%2==0 else -1) * (i / steps) * 2 * math.pi   # 0 → 2π
            #         x = int(node_position[0] + radius * math.cos(angle))
            #         y = int(node_position[1] + radius * math.sin(angle))

            #         pyautogui.moveTo(x, y)
            #         if is_still_mining():
            #             break
            #         time.sleep(delay)

            #     pyautogui.mouseUp(button='right')

        justMined = False
        while is_still_mining() and running:
            if (color_match(pyautogui.pixel(912, 780), 252)):
                pyautogui.mouseUp(button='left')
                time.sleep(1)
                hitting_count = 0
                remove_item()
                continue
            # gather_not_detected_count = 0
            justMined = True
            time.sleep(0.5)
            hitting_count += 1
            if hitting_count > 70:
                hitting_count = 0
                pyautogui.mouseUp(button='left')
                remove_item()
                continue

        if justMined or gather_not_detected_count > 0:
            # Keep the last aim point: resetting it to the screen center made
            # the retry click empty ground and walk off the node.
            if (color_match(pyautogui.pixel(912, 780), 252)):
                pyautogui.mouseUp(button='left')
                time.sleep(1)
                hitting_count = 0
                remove_item()
                continue
            gather_not_detected_count += 1
            if gather_not_detected_count < 3:
                gather_flicker_count+=1
                continue
            gather_not_detected_count = 0
            pyautogui.mouseUp(button='left')
            time.sleep(1)
            hitting_count = 0
            remove_item()
        if correct_pos == True:
            pyautogui.mouseUp(button='left')
            gather_flicker_count = 0
            correct_pos = False
        # -----------------------------------
        # DETECTION + TRACKING FIX
        # -----------------------------------

        frame = capture.grab()
        result = detect_node(frame)

        if DEBUG:
            return
        
        node = get_nearest_node(result.boxes)

        # -----------------------------------
        # IF NO NODE VISIBLE
        # -----------------------------------
        if node is None:
            not_found_count += 1
            move_x = False
            move_y = False
            update_label(f"Not Found")
            if not_found_count > 8:
                if not_found_count < 20:
                    wasd = ["w","a","s","d"][random.randint(0,3)]
                    press(wasd)
                    time.sleep(0.5)
                    release(wasd)
                else:

                    return
            else:
                time.sleep(0.5)
            continue
        
        # -----------------------------------
        # MOVEMENT
        # -----------------------------------
        bx, by, bw = node["bx"], node["by"], node["bw"]
        x1, y1, x2, y2 = node["xyxy"]

        # Gap from the player point to the box, per axis (0 while inside the box).
        # "Aligned" now means the player point is on/next to the box, not just
        # close to the box center.
        ex, ey = box_gap(x1, y1, x2, y2, CX, CY)
        abs_ex, abs_ey = abs(ex), abs(ey)

        # ---- Zones ----
        MID = 70       # gap large enough to hold the key down
        CLOSE = 25     # start correcting once the gap exceeds this
        NEAR = 8       # stop correcting once the gap drops under this (hysteresis)

        update_label(f"{int(bx)}, {int(by)} | {round(ex, 1)}, {round(ey, 1)}")
        # reset
        release_wasd()
        still_move = False

        # Hysteresis: once engaged, a key stays engaged until the gap is back
        # under NEAR, so detection jitter around CLOSE no longer toggles it.
        dir_x, move_x = axis_dir(ex, move_x, CLOSE, NEAR)
        dir_y, move_y = axis_dir(ey, move_y, CLOSE, NEAR)

        # ====================
        # X axis
        # ====================
        if dir_x:
            key = "d" if dir_x > 0 else "a"
            if abs_ex > MID:
                press(key)                      # hold, released next iteration
            else:
                press(key)
                time.sleep(0.08 if abs_ex < 40 else 0.2)
                release(key)
            still_move = True

        # ====================
        # Y axis
        # ====================
        if dir_y:
            key = "s" if dir_y > 0 else "w"
            if abs_ey > MID:
                press(key)
            else:
                press(key)
                time.sleep(0.08 if abs_ey < 40 else 0.2)
                release(key)
            still_move = True

        # Where to click once aligned: nearest point on the box (so the click is
        # always in the direction of the node), with the center kept as fallback.
        node_position = aim_point(x1, y1, x2, y2, CX, CY)
        node_center = (bx, by)
        correct_pos = not still_move

# -----------------------------------------
# GUI
# -----------------------------------------
def on_closing():
    global running
    running = False
#     root.destroy()
# root = tk.Tk()
# root.attributes("-topmost", True)
# root.geometry("300x100+100+100")

# label = tk.Label(root, text="Press f2 to start/pause the program", font=("Arial", 10))
# label.pack()

def main_keyListener():
    global running
    running = not running
    if running:
        threading.Thread(target=main, daemon=True).start()
    else:
        time.sleep(1)
        release_wasd()
        pyautogui.mouseUp(button='left')
        pyautogui.mouseUp(button='right')
        update_label("Press f6 to start/pause the program")

keyboard.add_hotkey('f6', main_keyListener)
keyboard.wait(  )
# root.mainloop()
