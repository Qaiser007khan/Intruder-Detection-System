import cv2
import numpy as np
import threading
import time
import pygame
from collections import deque
import math

class BoundaryAlarmSystem:
    def __init__(self):
        """Initialize the boundary alarm system"""
        # Initialize pygame for sound
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        
        # System state variables
        self.is_alarm_active = False
        self.boundary_lines = []
        self.current_line = []
        self.is_drawing = False
        self.motion_sensitivity = 30
        
        # Screen blinking variables
        self.blink_state = False
        self.last_blink_time = 0
        self.blink_interval = 0.2  # Faster blinking for more urgency (was 0.5)
        
        # Motion detection variables
        self.previous_frame = None
        self.motion_threshold = 30
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Create alarm sound
        self.alarm_sound = self.create_alarm_sound()
        self.alarm_thread = None
        
        print("Boundary Alarm System Initialized")
        print("Instructions:")
        print("- Click and drag to draw boundary lines")
        print("- Press 's' to stop alarm and reset system")
        print("- Press 'c' to clear all boundaries")
        print("- Press 'q' to quit")
        print("- Press '+/-' to adjust motion sensitivity")
        
    def create_alarm_sound(self):
        """Create alarm sound using pygame"""
        try:
            sample_rate = 22050
            duration = 0.5
            frequency1 = 800
            frequency2 = 600
            
            frames = int(duration * sample_rate)
            arr = np.zeros((frames, 2))
            
            # Create alternating tone pattern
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
        # Convert to grayscale and blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return []
        
        # Calculate frame difference
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY)[1]
        
        # Dilate to fill holes
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Find contours (handle different OpenCV versions)
        try:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except ValueError:
            # For older OpenCV versions that return 3 values
            _, contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        motion_points = []
        for contour in contours:
            if cv2.contourArea(contour) > 100:  # Filter small movements
                # Get center point of motion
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
    
    def check_boundary_crossing(self, motion_points):
        """Check if any motion points cross boundary lines"""
        for point in motion_points:
            for line in self.boundary_lines:
                if len(line) < 2:
                    continue
                    
                # Check distance to each line segment
                for i in range(len(line) - 1):
                    p1 = line[i]
                    p2 = line[i + 1]
                    
                    distance = self.point_to_line_distance(point, p1, p2)
                    
                    if distance < 15:  # Crossing threshold
                        self.trigger_alarm()
                        return True
        return False
    
    def trigger_alarm(self):
        """Trigger the alarm system"""
        if self.is_alarm_active:
            return
            
        self.is_alarm_active = True
        print("🚨 BOUNDARY CROSSED! ALARM ACTIVATED! Press 's' to reset 🚨")
        
        # Start alarm sound in separate thread
        if self.alarm_sound:
            self.alarm_thread = threading.Thread(target=self.play_alarm, daemon=True)
            self.alarm_thread.start()
    
    def play_alarm(self):
        """Play urgent danger alarm sound in loop until stopped"""
        while self.is_alarm_active:
            try:
                if self.alarm_sound:
                    self.alarm_sound.play()
                time.sleep(0.4)  # Faster repetition for urgency (was 0.6)
            except Exception as e:
                print(f"Alarm sound error: {e}")
                break
    
    def reset_alarm(self):
        """Reset alarm system"""
        self.is_alarm_active = False
        self.blink_state = False  # Reset blinking state
        if self.alarm_sound:
            self.alarm_sound.stop()
        print("System Reset - Monitoring Resumed")
    
    def clear_boundaries(self):
        """Clear all drawn boundary lines"""
        self.boundary_lines = []
        self.current_line = []
        print(f"All boundaries cleared. Draw new boundaries.")
    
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
        
        # Toggle blink state based on time interval
        if current_time - self.last_blink_time > self.blink_interval:
            self.blink_state = not self.blink_state
            self.last_blink_time = current_time
        
        # Apply red overlay when blink_state is True
        if self.blink_state:
            # Create red overlay
            red_overlay = np.zeros_like(frame)
            red_overlay[:, :] = (0, 0, 255)  # Red color in BGR format
            
            # Blend the overlay with the original frame
            # Alpha blend: result = (1-alpha) * original + alpha * overlay
            alpha = 0.3  # Transparency level (0.0 = transparent, 1.0 = opaque)
            frame = cv2.addWeighted(frame, 1-alpha, red_overlay, alpha, 0)
            
            # Add blinking border
            border_thickness = 10
            cv2.rectangle(frame, 
                         (0, 0), 
                         (frame.shape[1], frame.shape[0]), 
                         (0, 0, 255), 
                         border_thickness)
        
        return frame

    def draw_overlays(self, frame, motion_points):
        """Draw boundary lines and motion points on frame"""
        # Apply screen blinking effect first if alarm is active
        frame = self.apply_screen_blink_effect(frame)
        
        # Draw motion points
        for point in motion_points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1)  # Red circles for motion
            cv2.circle(frame, point, 8, (0, 0, 255), 1)   # Red outline
        
        # Draw boundary lines (handle numpy array conversion safely)
        for line in self.boundary_lines:
            if len(line) > 1:
                try:
                    pts = np.array(line, np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], False, (0, 255, 0), 3)  # Green boundary lines
                except:
                    # Fallback: draw line segments individually
                    for i in range(len(line) - 1):
                        cv2.line(frame, line[i], line[i+1], (0, 255, 0), 3)
        
        # Draw current line being drawn
        if len(self.current_line) > 1:
            try:
                pts = np.array(self.current_line, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, (0, 255, 255), 2)  # Yellow current line
            except:
                # Fallback: draw line segments individually
                for i in range(len(self.current_line) - 1):
                    cv2.line(frame, self.current_line[i], self.current_line[i+1], (0, 255, 255), 2)
        
        # Draw status information with enhanced visibility during alarm
        if self.is_alarm_active:
            # Enhanced alarm status with background
            status_bg_color = (0, 0, 150) if self.blink_state else (0, 0, 200)
            cv2.rectangle(frame, (5, 5), (400, 35), status_bg_color, -1)
            cv2.putText(frame, "ALARM ACTIVE!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
            # Normal status
            cv2.rectangle(frame, (5, 5), (200, 35), (0, 100, 0), -1)
            cv2.putText(frame, "MONITORING", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Other status information
        cv2.putText(frame, f"Boundaries: {len(self.boundary_lines)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Sensitivity: {self.motion_sensitivity}", (10, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Show instructions with better visibility
        instructions = [
            "s: Stop alarm/Reset",
            "c: Clear boundaries", 
            "+/-: Adjust sensitivity",
            "q: Quit"
        ]
        
        # Add semi-transparent background for instructions
        instruction_bg_height = len(instructions) * 20 + 10
        instruction_bg = np.zeros((instruction_bg_height, 250, 3), dtype=np.uint8)
        instruction_bg[:, :] = (50, 50, 50)  # Dark gray background
        
        # Overlay instruction background
        y_start = frame.shape[0] - instruction_bg_height
        frame[y_start:frame.shape[0], 0:250] = cv2.addWeighted(
            frame[y_start:frame.shape[0], 0:250], 0.7, 
            instruction_bg, 0.3, 0
        )
        
        for i, instruction in enumerate(instructions):
            cv2.putText(frame, instruction, (10, frame.shape[0] - 80 + i*20), 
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
        
        # Set up window and mouse callback
        cv2.namedWindow('Boundary Alarm System', cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback('Boundary Alarm System', self.mouse_callback)
        
        print("\nCamera started. System ready!")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect motion
                motion_points = self.detect_motion(frame)
                
                # Check for boundary crossings
                if motion_points and len(self.boundary_lines) > 0:
                    self.check_boundary_crossing(motion_points)
                
                # Draw overlays
                frame = self.draw_overlays(frame, motion_points)
                
                # Display frame
                cv2.imshow('Boundary Alarm System', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.reset_alarm()
                elif key == ord('c'):
                    self.clear_boundaries()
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
        print("System cleaned up. Goodbye!")

def main():
    """Main function to run the boundary alarm system"""
    system = BoundaryAlarmSystem()
    system.run()

if __name__ == "__main__":
    main()
