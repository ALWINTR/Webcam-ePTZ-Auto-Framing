"""
AI Auto-Framing & Virtual Tracking Camera (ePTZ)
Tracks a person in real time using a standard PC webcam.
The virtual camera dynamically pans, tilts, and zooms to follow movement.
"""

import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

class VirtualPTZCamera:
    def __init__(self, frame_w, frame_h, aspect_ratio=16/9, smooth_factor=0.08, zoom_margin=1.8):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.aspect_ratio = aspect_ratio
        self.smooth_factor = smooth_factor
        self.zoom_margin = zoom_margin  # Multiplier for bounding box to determine framing size
        
        # Virtual camera current state (x, y, w, h)
        # Start fully zoomed out (centered)
        self.cam_w = float(frame_w)
        self.cam_h = float(frame_w / aspect_ratio)
        if self.cam_h > frame_h:
            self.cam_h = float(frame_h)
            self.cam_w = float(frame_h * aspect_ratio)
        
        self.cam_x = float((frame_w - self.cam_w) / 2)
        self.cam_y = float((frame_h - self.cam_h) / 2)
        
        # Min and Max allowed crop width
        self.min_w = int(frame_w * 0.35)  # Max digital zoom
        self.max_w = int(frame_w)         # Min digital zoom (wide view)

    def update(self, target_box=None):
        """
        target_box: (x, y, w, h) bounding box of the tracked person in raw frame pixels.
        """
        if target_box is not None:
            bx, by, bw, bh = target_box
            
            # Desired camera center: center on upper body / chest (elevated by 15% of height for headroom)
            target_center_x = bx + bw / 2.0
            target_center_y = by + bh * 0.35  # Look near eyes/chest level (rule of thirds)
            
            # Calculate desired framing size based on subject height
            desired_h = bh * self.zoom_margin
            desired_w = desired_h * self.aspect_ratio
            
            # Clamp desired zoom size
            desired_w = np.clip(desired_w, self.min_w, self.max_w)
            desired_h = desired_w / self.aspect_ratio
            
            # Calculate top-left target position
            target_cam_x = target_center_x - desired_w / 2.0
            target_cam_y = target_center_y - desired_h / 2.0
        else:
            # If no target detected, slowly glide back to full centered frame
            desired_w = float(self.max_w)
            desired_h = desired_w / self.aspect_ratio
            target_cam_x = (self.frame_w - desired_w) / 2.0
            target_cam_y = (self.frame_h - desired_h) / 2.0

        # Boundary constraints for targets
        target_cam_x = np.clip(target_cam_x, 0, self.frame_w - desired_w)
        target_cam_y = np.clip(target_cam_y, 0, self.frame_h - desired_h)

        # Smooth cinematic interpolation (Exponential Moving Average / Low-pass filter)
        alpha = self.smooth_factor
        self.cam_x += (target_cam_x - self.cam_x) * alpha
        self.cam_y += (target_cam_y - self.cam_y) * alpha
        self.cam_w += (desired_w - self.cam_w) * (alpha * 0.7)  # Zoom slightly slower than pan
        self.cam_h = self.cam_w / self.aspect_ratio

        # Ensure floating coordinates stay within raw image bounds
        self.cam_x = np.clip(self.cam_x, 0, self.frame_w - self.cam_w)
        self.cam_y = np.clip(self.cam_y, 0, self.frame_h - self.cam_h)

        return (int(self.cam_x), int(self.cam_y), int(self.cam_w), int(self.cam_h))

    def crop_frame(self, frame, out_w=1280, out_h=720):
        cx, cy, cw, ch = int(self.cam_x), int(self.cam_y), int(self.cam_w), int(self.cam_h)
        # Guarantee valid slice range
        cx = max(0, min(cx, self.frame_w - 1))
        cy = max(0, min(cy, self.frame_h - 1))
        cw = max(10, min(cw, self.frame_w - cx))
        ch = max(10, min(ch, self.frame_h - cy))

        cropped = frame[cy:cy+ch, cx:cx+cw]
        return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def run_tracker():
    print("[INFO] Loading YOLOv8 nano model for person detection...")
    # yolov8n is fast and runs in real time on PC CPU / GPU
    model = YOLO("yolov8n.pt")

    print("[INFO] Opening PC camera (index 0)...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW for fast startup on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Could not open PC camera. Make sure no other app (Zoom, Teams, Camera) is using it.")
        sys.exit(1)

    # Attempt to request 1280x720 or 1920x1080 for higher digital zoom quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Read actual dimensions
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera initialized at: {actual_w}x{actual_h}")

    ptz = VirtualPTZCamera(actual_w, actual_h, aspect_ratio=16/9, smooth_factor=0.07, zoom_margin=1.7)

    show_pip = True
    active_track_id = None
    fps_time = time.time()
    fps = 0.0

    print("\n" + "="*50)
    print(" CAMERA TRACKING ACTIVE")
    print(" Keys:")
    print("   [q] : Quit")
    print("   [p] : Toggle Radar / PiP Wide View")
    print("   [+] : Zoom In (tighter framing)")
    print("   [-] : Zoom Out (wider framing)")
    print("   [[] : Slower / more cinematic camera movement")
    print("   []] : Faster / snappier camera movement")
    print("="*50 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame from camera.")
            time.sleep(0.01)
            continue

        # Run YOLO detection & tracking on class 0 (person)
        results = model.track(frame, classes=[0], persist=True, verbose=False, conf=0.45)

        target_box = None
        best_box = None
        best_area = 0

        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            # Select target person: stick with active_track_id if visible, or choose closest/largest person
            for i, box in enumerate(boxes):
                xywh = box.xywh[0].cpu().numpy()
                track_id = int(box.id[0].item()) if box.id is not None else i
                area = xywh[2] * xywh[3]

                if active_track_id is not None and track_id == active_track_id:
                    best_box = (int(xywh[0] - xywh[2]/2), int(xywh[1] - xywh[3]/2), int(xywh[2]), int(xywh[3]))
                    break
                elif area > best_area:
                    best_area = area
                    best_box = (int(xywh[0] - xywh[2]/2), int(xywh[1] - xywh[3]/2), int(xywh[2]), int(xywh[3]))
                    active_track_id = track_id

            target_box = best_box

        # Update virtual camera position smoothly
        crop_rect = ptz.update(target_box)

        # Generate dynamically framed "moving camera" output
        tracked_view = ptz.crop_frame(frame, out_w=1280, out_h=720)

        # Calculate FPS
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, (now - fps_time)))
        fps_time = now

        # Draw HUD on tracked output
        cv2.putText(tracked_view, f"Auto-Tracking Active | FPS: {fps:.1f}", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2)
        cv2.putText(tracked_view, f"Zoom Margin: {ptz.zoom_margin:.1f}x | Smooth: {ptz.smooth_factor:.2f}", 
                    (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Optional Picture-in-Picture (PiP) Radar in bottom-right corner showing wide sensor view
        if show_pip:
            pip_w = 320
            pip_h = int(pip_w * (actual_h / actual_w))
            radar_frame = frame.copy()

            # Draw virtual camera crop viewport (yellow box)
            cx, cy, cw, ch = crop_rect
            cv2.rectangle(radar_frame, (cx, cy), (cx + cw, cy + ch), (0, 230, 255), 3)
            
            # Draw detected person box (green box)
            if target_box:
                tx, ty, tw, th = target_box
                cv2.rectangle(radar_frame, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 2)

            # Resize and overlay onto tracked_view
            pip_small = cv2.resize(radar_frame, (pip_w, pip_h))
            # Border for PiP
            cv2.rectangle(pip_small, (0, 0), (pip_w - 1, pip_h - 1), (50, 50, 50), 2)
            cv2.putText(pip_small, "Wide Sensor View", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)

            margin = 20
            tracked_view[720 - pip_h - margin : 720 - margin, 1280 - pip_w - margin : 1280 - margin] = pip_small

        cv2.imshow("AI Auto-Tracking Camera (ePTZ)", tracked_view)

        # Handle Keyboard Inputs
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or Esc
            break
        elif key == ord('p'):
            show_pip = not show_pip
        elif key == ord('+') or key == ord('='):
            ptz.zoom_margin = max(1.1, ptz.zoom_margin - 0.1)
        elif key == ord('-') or key == ord('_'):
            ptz.zoom_margin = min(3.0, ptz.zoom_margin + 0.1)
        elif key == ord('['):
            ptz.smooth_factor = max(0.02, ptz.smooth_factor - 0.01)
        elif key == ord(']'):
            ptz.smooth_factor = min(0.30, ptz.smooth_factor + 0.01)

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Exited cleanly.")

if __name__ == "__main__":
    run_tracker()
