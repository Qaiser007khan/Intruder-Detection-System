import cv2
import numpy as np
import threading
import time
import pygame
from collections import deque
import math

class BoundaryAlarmSystem:
    def __init__(self):
        """Initialize the boundary alarm system with person detection and distance measurement"""
        # Initialize pygame for sound
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        
        # Distance measurement constants (from int_pos_demo.py)
        self.KNOWN_HEIGHT_CM = 155  # Average human height in cm
        self.FOCAL_LENGTH = 1400    # Camera focal length (calibrated)
        self.FRAME_WIDTH = 1280
        self.FRAME_HEIGHT = 720
        
        # System state variables
        self.is_alarm_active = False
        self.boundary_lines = []
        self.current_line = []
        self.is_drawing = False
        self.motion_sensitivity = 30
        
        # Screen blinking variables
        self.blink_state = False
        self.last_blink_time = 0
        self.blink_interval = 0.2
        
        # Motion detection variables
        self.previous_frame = None
        self.motion_threshold = 30
        
        # Person detection variables
        self.person_detection_enabled = True
        self.person_confidence_threshold = 0.5
        self.detected_persons = []
        
        # Distance display variables
        self.show_distance_overlay = True  # Toggle for showing distances on all persons
        self.distance_threshold_m = 5.0    # Alert threshold in meters
        
        # Initialize person detection models
        self.init_person_detection()
        
        # Camera setup
        self.cap = cv2.VideoCapture("rtsp://admin:Admin786@101.50.88.211:554/Stream/Channel01", cv2.CAP_FFMPEG)
        # self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.FRAME_HEIGHT)
        
        # Create alarm sound
        self.alarm_sound = self.create_alarm_sound()
        self.alarm_thread = None
        
        print("Enhanced Boundary Alarm System with Distance Measurement Initialized")
        print("Instructions:")
        print("- Click and drag to draw boundary lines")
        print("- Press 's' to stop alarm and reset system")
        print("- Press 'c' to clear all boundaries")
        print("- Press 'p' to toggle person detection on/off")
        print("- Press 'd' to toggle distance overlay display")
        print("- Press 'q' to quit")
        print("- Press '+/-' to adjust motion sensitivity")
        
    def init_person_detection(self):
        """Initialize person detection using multiple methods"""
        self.detection_methods = []
        
        # Method 1: Try to load YOLO (if available)
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO('yolov8n.pt')  # Load YOLOv8 nano model
            self.detection_methods.append(('yolov8', self.yolo_model, None))
            print("✓ YOLOv8 person detection loaded")
        except Exception as e:
            print(f"⚠ YOLOv8 loading failed: {e}.")
        
        if not self.detection_methods:
            print("⚠ No person detection methods available. Falling back to motion-only detection.")
            self.person_detection_enabled = False
    
    def calculate_distance(self, bbox):
        """Calculate distance to person based on bounding box height"""
        x, y, w, h = bbox
        
        if h <= 0:
            return 0.0
        
        # Calculate distance using the height of the bounding box
        distance_cm = (self.KNOWN_HEIGHT_CM * self.FOCAL_LENGTH) / h
        distance_m = distance_cm / 100
        
        return distance_m
    
    def get_position_in_zone(self, person_center_x, zone_bounds=None):
        """Determine position of person (Left, Center, Right) within frame or zone"""
        if zone_bounds:
            x_zone, _, w_zone, _ = zone_bounds
            if person_center_x < x_zone + w_zone / 3:
                return "Left"
            elif person_center_x < x_zone + 2 * w_zone / 3:
                return "Center"
            else:
                return "Right"
        else:
            # Use frame width for position calculation
            if person_center_x < self.FRAME_WIDTH / 3:
                return "Left"
            elif person_center_x < 2 * self.FRAME_WIDTH / 3:
                return "Center"
            else:
                return "Right"
    
    def detect_persons_yolo(self, frame, model, _):
        """Detect persons using YOLOv8 with distance calculation"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Perform inference
        results = model(rgb_frame, conf=self.person_confidence_threshold, classes=[0])[0]
        
        persons = []
        for r in results.boxes.data:
            x1, y1, x2, y2, conf, cls = r.tolist()
            if int(cls) == 0:  # Person class
                w = x2 - x1
                h = y2 - y1
                bbox = (int(x1), int(y1), int(w), int(h))
                
                # Calculate distance
                distance_m = self.calculate_distance(bbox)
                
                # Add padding (10 pixels) from the edges
                padding = 10
                
                # Calculate center and padded side points
                center_x = x1 + w/2
                center_y = y1 + h/2
                
                # Calculate position within frame
                position = self.get_position_in_zone(center_x)
                
                # Add center and side points with padding
                tracking_points = {
                    'center': (int(center_x), int(center_y)),
                    'top': (int(center_x), int(y1 + padding)),
                    'bottom': (int(center_x), int(y2 - padding)),
                    'left': (int(x1 + padding), int(center_y)),
                    'right': (int(x2 - padding), int(center_y)),
                    'head': (int(center_x), int(y1 + 0.3 * h))  # Head position for intrusion detection
                }
                
                persons.append({
                    'bbox': bbox,
                    'confidence': float(conf),
                    'tracking_points': tracking_points,
                    'distance_m': distance_m,
                    'position': position
                })
        
        return persons
    
    def detect_persons(self, frame):
        """Detect persons using available methods"""
        if not self.person_detection_enabled or not self.detection_methods:
            return []
        
        all_persons = []
        
        for method_name, *method_data in self.detection_methods:
            try:
                if method_name == 'yolov8':
                    net, _ = method_data
                    persons = self.detect_persons_yolo(frame, net, None)
                
                all_persons.extend(persons)
                
                # If we found persons with YOLOv8, we can skip others for performance
                if persons and method_name == 'yolov8':
                    break
                    
            except Exception as e:
                print(f"Error in {method_name} detection: {e}")
                continue
        
        # Remove duplicate detections
        filtered_persons = self.filter_duplicate_detections(all_persons)
        return filtered_persons
    
    def filter_duplicate_detections(self, persons):
        """Filter out duplicate person detections based on overlap"""
        if len(persons) <= 1:
            return persons
        
        filtered = []
        for person in persons:
            x1, y1, w1, h1 = person['bbox']
            is_duplicate = False
            
            for existing in filtered:
                x2, y2, w2, h2 = existing['bbox']
                
                # Calculate overlap
                overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                overlap_area = overlap_x * overlap_y
                
                area1 = w1 * h1
                area2 = w2 * h2
                union_area = area1 + area2 - overlap_area
                
                if union_area > 0 and overlap_area / union_area > 0.3:  # 30% overlap threshold
                    is_duplicate = True
                    # Keep the one with higher confidence
                    if person['confidence'] > existing['confidence']:
                        filtered.remove(existing)
                        filtered.append(person)
                    break
            
            if not is_duplicate:
                filtered.append(person)
        
        return filtered
    
    def create_alarm_sound(self):
        """Create alarm sound using pygame"""
        try:
            sample_rate = 22050
            duration = 0.5
            frequency1 = 800
            frequency2 = 600
            
            frames = int(duration * sample_rate)
            arr = np.zeros((frames, 2))
            
            for i in range(frames):
                if i < frames // 2:
                    wave = np.sin(2 * np.pi * frequency1 * i / sample_rate)
                else:
                    wave = np.sin(2 * np.pi * frequency2 * i / sample_rate)
                arr[i] = [wave * 0.3, wave * 0.3]
            
            arr = (arr * 32767).astype(np.int16)
            return pygame.sndarray.make_sound(arr)
            
        except Exception as e:
            print(f"Warning: Could not create alarm sound: {e}")
            return None
    
    def detect_motion(self, frame):
        """Detect motion between consecutive frames"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return []
        
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        try:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except ValueError:
            _, contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        motion_points = []
        for contour in contours:
            if cv2.contourArea(contour) > 100:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    motion_points.append((cx, cy))
        
        self.previous_frame = gray
        return motion_points
    
    def point_to_line_distance(self, point, line_start, line_end):
        """Calculate minimum distance from point to line segment"""
        px, py = point
        x1, y1 = line_start
        x2, y2 = line_end
        
        A = px - x1
        B = py - y1
        C = x2 - x1
        D = y2 - y1
        
        dot = A * C + B * D
        len_sq = C * C + D * D
        
        if len_sq == 0:
            return math.sqrt(A * A + B * B)
        
        param = dot / len_sq
        
        if param < 0:
            xx, yy = x1, y1
        elif param > 1:
            xx, yy = x2, y2
        else:
            xx = x1 + param * C
            yy = y1 + param * D
        
        dx = px - xx
        dy = py - yy
        return math.sqrt(dx * dx + dy * dy)
    
    def is_person_crossing_boundary(self, persons):
        """Check if any detected person's points are crossing boundary lines"""
        crossing_persons = []
        
        for person in persons:
            is_crossing = False
            tracking_points = person['tracking_points']
            
            for line in self.boundary_lines:
                if len(line) < 2:
                    continue
                    
                for i in range(len(line) - 1):
                    p1 = line[i]
                    p2 = line[i + 1]
                    
                    # Check each tracking point
                    for point_name, point in tracking_points.items():
                        distance = self.point_to_line_distance(point, p1, p2)
                        
                        if distance < 20:  # Person crossing threshold
                            is_crossing = True
                            print(f"Crossing detected at {point_name} point - Distance: {person['distance_m']:.2f}m - Position: {person['position']}")
                            break
                            
                    if is_crossing:
                        break
                        
                if is_crossing:
                    crossing_persons.append(person)
                    break
        
        return crossing_persons
    
    def check_boundary_crossing(self, motion_points, persons):
        """Enhanced boundary crossing check with person detection and distance"""
        if not motion_points or not self.boundary_lines:
            return False
        
        # If person detection is enabled and working
        if self.person_detection_enabled and self.detection_methods:
            # Check if any detected persons are crossing boundaries
            crossing_persons = self.is_person_crossing_boundary(persons)
            
            if crossing_persons:
                person = crossing_persons[0]
                print(f"INTRUDER ALERT! Person crossing boundary!")
                print(f"  - Distance: {person['distance_m']:.2f} meters")
                print(f"  - Position: {person['position']}")
                print(f"  - Confidence: {person['confidence']:.2f}")
                self.trigger_alarm()
                return True
            
            # If we have person detection but no persons detected crossing, check if motion might be a person
            if not persons:  # No persons detected at all
                # Fall back to motion detection but be more cautious
                for point in motion_points:
                    for line in self.boundary_lines:
                        if len(line) < 2:
                            continue
                            
                        for i in range(len(line) - 1):
                            p1 = line[i]
                            p2 = line[i + 1]
                            distance = self.point_to_line_distance(point, p1, p2)
                            
                            if distance < 15:
                                print("Motion detected crossing boundary (no person detected - possible false positive or detection failure)")
                                return False  # Don't trigger for non-person motion
            
            return False
        
        else:
            # Person detection disabled or not available - use original motion detection
            for point in motion_points:
                for line in self.boundary_lines:
                    if len(line) < 2:
                        continue
                        
                    for i in range(len(line) - 1):
                        p1 = line[i]
                        p2 = line[i + 1]
                        distance = self.point_to_line_distance(point, p1, p2)
                        
                        if distance < 15:
                            self.trigger_alarm()
                            return True
            return False
    
    def trigger_alarm(self):
        """Trigger the alarm system"""
        if self.is_alarm_active:
            return
            
        self.is_alarm_active = True
        print("🚨 PERSON DETECTED CROSSING BOUNDARY! ALARM ACTIVATED! Press 's' to reset 🚨")
        
        if self.alarm_sound:
            self.alarm_thread = threading.Thread(target=self.play_alarm, daemon=True)
            self.alarm_thread.start()
    
    def play_alarm(self):
        """Play urgent danger alarm sound in loop until stopped"""
        while self.is_alarm_active:
            try:
                if self.alarm_sound:
                    self.alarm_sound.play()
                time.sleep(0.4)
            except Exception as e:
                print(f"Alarm sound error: {e}")
                break
    
    def reset_alarm(self):
        """Reset alarm system"""
        self.is_alarm_active = False
        self.blink_state = False
        if self.alarm_sound:
            self.alarm_sound.stop()
        print("System Reset - Monitoring Resumed")
    
    def clear_boundaries(self):
        """Clear all drawn boundary lines"""
        self.boundary_lines = []
        self.current_line = []
        print(f"All boundaries cleared. Draw new boundaries.")
    
    def toggle_person_detection(self):
        """Toggle person detection on/off"""
        if self.detection_methods:
            self.person_detection_enabled = not self.person_detection_enabled
            status = "ENABLED" if self.person_detection_enabled else "DISABLED"
            print(f"Person detection {status}")
        else:
            print("Person detection not available (no detection methods loaded)")
    
    def toggle_distance_overlay(self):
        """Toggle distance overlay display"""
        self.show_distance_overlay = not self.show_distance_overlay
        status = "ENABLED" if self.show_distance_overlay else "DISABLED"
        print(f"Distance overlay {status}")
    
    def adjust_sensitivity(self, increase=True):
        """Adjust motion detection sensitivity"""
        if increase and self.motion_sensitivity < 80:
            self.motion_sensitivity += 5
        elif not increase and self.motion_sensitivity > 10:
            self.motion_sensitivity -= 5
        
        self.motion_threshold = self.motion_sensitivity
        print(f"Motion sensitivity: {self.motion_sensitivity}")
    
    def apply_screen_blink_effect(self, frame):
        """Apply blinking red overlay effect when alarm is active"""
        if not self.is_alarm_active:
            return frame
        
        current_time = time.time()
        
        if current_time - self.last_blink_time > self.blink_interval:
            self.blink_state = not self.blink_state
            self.last_blink_time = current_time
        
        if self.blink_state:
            red_overlay = np.zeros_like(frame)
            red_overlay[:, :] = (0, 0, 255)
            
            alpha = 0.3
            frame = cv2.addWeighted(frame, 1-alpha, red_overlay, alpha, 0)
            
            border_thickness = 10
            cv2.rectangle(frame, 
                         (0, 0), 
                         (frame.shape[1], frame.shape[0]), 
                         (0, 0, 255), 
                         border_thickness)
        
        return frame

    def draw_overlays(self, frame, motion_points, persons):
        """Draw boundary lines, motion points, person detections with distances on frame"""
        frame = self.apply_screen_blink_effect(frame)
        
        # Draw detected persons with distance information
        for person in persons:
            x, y, w, h = person['bbox']
            confidence = person['confidence']
            distance_m = person['distance_m']
            position = person['position']
            
            # Determine if person is crossing boundary
            is_crossing = False
            for crossing_person in self.is_person_crossing_boundary([person]):
                if crossing_person == person:
                    is_crossing = True
                    break
            
            # Color coding: Red for intruders, Green for normal detection, Yellow for close distance
            if is_crossing:
                color = (0, 0, 255)  # Red for intruders
                label_prefix = "INTRUDER"
            elif distance_m < self.distance_threshold_m:
                color = (0, 255, 255)  # Yellow for close persons
                label_prefix = "CLOSE"
            else:
                color = (0, 255, 0)  # Green for normal
                label_prefix = "Person"
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw confidence and distance labels
            label = f"{label_prefix}: {confidence:.2f}"
            cv2.putText(frame, label, (x, y - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Always show distance for intruders, optionally for others
            if is_crossing or self.show_distance_overlay:
                distance_label = f"{distance_m:.2f}m ({position})"
                cv2.putText(frame, distance_label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw tracking points (head point more prominently for intruders)
            for point_name, point in person['tracking_points'].items():
                if point_name == 'head':
                    # Special handling for head point
                    if is_crossing:
                        cv2.circle(frame, point, 8, (0, 0, 255), -1)  # Red filled circle for intruder head
                        cv2.circle(frame, point, 12, (0, 0, 255), 2)  # Red outer circle
                    else:
                        cv2.circle(frame, point, 5, (255, 255, 0), -1)  # Yellow filled circle for normal head
                elif point_name == 'center':
                    cv2.circle(frame, point, 3, (255, 0, 0), -1)  # Blue center
                else:
                    # Other tracking points
                    point_color = (0, 255, 255) if not is_crossing else (0, 0, 255)
                    cv2.circle(frame, point, 2, point_color, -1)
        
        # Draw boundary lines
        for line in self.boundary_lines:
            if len(line) > 1:
                try:
                    pts = np.array(line, np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], False, (0, 255, 0), 3)
                except:
                    for i in range(len(line) - 1):
                        cv2.line(frame, line[i], line[i+1], (0, 255, 0), 3)
        
        # Draw current line being drawn
        if len(self.current_line) > 1:
            try:
                pts = np.array(self.current_line, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, (0, 255, 255), 2)
            except:
                for i in range(len(self.current_line) - 1):
                    cv2.line(frame, self.current_line[i], self.current_line[i+1], (0, 255, 255), 2)
        
        # Draw status information
        if self.is_alarm_active:
            status_bg_color = (0, 0, 150) if self.blink_state else (0, 0, 200)
            cv2.rectangle(frame, (5, 5), (450, 35), status_bg_color, -1)
            cv2.putText(frame, "PERSON INTRUSION ALARM!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
            cv2.rectangle(frame, (5, 5), (200, 35), (0, 100, 0), -1)
            cv2.putText(frame, "MONITORING", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Status information
        cv2.putText(frame, f"Boundaries: {len(self.boundary_lines)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Sensitivity: {self.motion_sensitivity}", (10, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Person detection status
        person_status = "ON" if self.person_detection_enabled else "OFF"
        color = (0, 255, 0) if self.person_detection_enabled else (0, 0, 255)
        cv2.putText(frame, f"Person Detection: {person_status}", (10, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        cv2.putText(frame, f"Persons detected: {len(persons)}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Distance overlay status
        distance_status = "ON" if self.show_distance_overlay else "OFF"
        cv2.putText(frame, f"Distance Overlay: {distance_status}", (10, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Count intruders for display
        intruder_count = len(self.is_person_crossing_boundary(persons))
        if intruder_count > 0:
            cv2.putText(frame, f"Intruders: {intruder_count}", (20, frame.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        # Instructions
        instructions = [
            "s: Stop alarm/Reset",
            "c: Clear boundaries", 
            "p: Toggle person detection",
            "d: Toggle distance overlay",
            "+/-: Adjust sensitivity",
            "q: Quit"
        ]
        
        instruction_bg_height = len(instructions) * 20 + 10
        instruction_bg = np.zeros((instruction_bg_height, 300, 3), dtype=np.uint8)
        instruction_bg[:, :] = (50, 50, 50)
        
        y_start = frame.shape[0] - instruction_bg_height
        frame[y_start:frame.shape[0], 0:300] = cv2.addWeighted(
            frame[y_start:frame.shape[0], 0:300], 0.7, 
            instruction_bg, 0.3, 0
        )
        
        for i, instruction in enumerate(instructions):
            cv2.putText(frame, instruction, (10, frame.shape[0] - 120 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing boundary lines"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.is_drawing = True
            self.current_line = [(x, y)]
            
        elif event == cv2.EVENT_MOUSEMOVE and self.is_drawing:
            self.current_line.append((x, y))
            
        elif event == cv2.EVENT_LBUTTONUP:
            if self.is_drawing and len(self.current_line) > 1:
                self.boundary_lines.append(self.current_line.copy())
                print(f"Boundary line added. Total lines: {len(self.boundary_lines)}")
            
            self.is_drawing = False
            self.current_line = []
    
    def run(self):
        """Main program loop"""
        if not self.cap.isOpened():
            print("Error: Could not open camera")
            return
        
        cv2.namedWindow('Enhanced Boundary Alarm System with Distance', cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback('Enhanced Boundary Alarm System with Distance', self.mouse_callback)
        
        print("\nCamera started. Enhanced system with distance measurement ready!")
        if not self.detection_methods:
            print("⚠ Warning: No person detection methods available. System will work in motion-only mode.")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame. Reinitializing stream...")
                    self.cap.release()
                    self.cap = cv2.VideoCapture("rtsp://admin:Admin786@101.50.88.211:554/Stream/Channel01", cv2.CAP_FFMPEG)
                    continue
                
                # frame = cv2.flip(frame, 1)
                
                # Detect motion
                motion_points = self.detect_motion(frame)
                
                # Detect persons with distance calculation
                persons = self.detect_persons(frame) if self.person_detection_enabled else []
                
                # Check for boundary crossings
                if motion_points and len(self.boundary_lines) > 0:
                    self.check_boundary_crossing(motion_points, persons)
                
                # Draw overlays with distance information
                frame = self.draw_overlays(frame, motion_points, persons)
                
                # Resize for display
                display_frame = cv2.resize(frame, (1280, 720))
                cv2.imshow('Enhanced Boundary Alarm System with Distance', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.reset_alarm()
                elif key == ord('c'):
                    self.clear_boundaries()
                elif key == ord('p'):
                    self.toggle_person_detection()
                elif key == ord('d'):
                    self.toggle_distance_overlay()
                elif key == ord('+') or key == ord('='):
                    self.adjust_sensitivity(True)
                elif key == ord('-'):
                    self.adjust_sensitivity(False)
                    
        except KeyboardInterrupt:
            print("\nProgram interrupted by user")
            
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.is_alarm_active = False
        if self.alarm_sound:
            self.alarm_sound.stop()
        self.cap.release()
        cv2.destroyAllWindows()
        print("Enhanced system with distance measurement cleaned up. Goodbye!")

def main():
    """Main function to run the enhanced boundary alarm system with distance measurement"""
    system = BoundaryAlarmSystem()
    system.run()

if __name__ == "__main__":
    main()