import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
import pygame
from collections import deque
import math

class BoundaryAlarmSystem:
    def __init__(self, master):
        self.master = master
        self.master.title("Live Camera Boundary Alarm System")
        self.master.geometry("1000x800")
        self.master.configure(bg='#2c3e50')
        
        # Initialize pygame for sound
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        
        # Camera and processing variables
        self.cap = None
        self.is_running = False
        self.is_alarm_active = False
        self.boundary_lines = []
        self.current_line = []
        self.is_drawing = False
        self.motion_sensitivity = 30
        self.alarm_sound = None
        
        # Motion detection variables
        self.previous_frame = None
        self.motion_threshold = 30
        self.motion_points = deque(maxlen=1000)
        
        # Threading
        self.camera_thread = None
        self.alarm_thread = None
        
        self.setup_gui()
        self.create_alarm_sound()
        
    def setup_gui(self):
        # Title
        title_label = tk.Label(
            self.master, 
            text="🚨 Live Camera Boundary Alarm System", 
            font=("Arial", 20, "bold"),
            bg='#2c3e50', 
            fg='white'
        )
        title_label.pack(pady=10)
        
        # Control panel
        control_frame = tk.Frame(self.master, bg='#34495e')
        control_frame.pack(pady=10, padx=20, fill='x')
        
        # Buttons
        self.start_btn = tk.Button(
            control_frame, 
            text="Start Camera", 
            command=self.start_camera,
            bg='#27ae60', 
            fg='white', 
            font=("Arial", 12, "bold"),
            padx=20, 
            pady=5
        )
        self.start_btn.pack(side='left', padx=5)
        
        self.stop_btn = tk.Button(
            control_frame, 
            text="Stop Camera", 
            command=self.stop_camera,
            bg='#e74c3c', 
            fg='white', 
            font=("Arial", 12, "bold"),
            padx=20, 
            pady=5,
            state='disabled'
        )
        self.stop_btn.pack(side='left', padx=5)
        
        self.clear_btn = tk.Button(
            control_frame, 
            text="Clear Boundary", 
            command=self.clear_boundary,
            bg='#f39c12', 
            fg='white', 
            font=("Arial", 12, "bold"),
            padx=20, 
            pady=5
        )
        self.clear_btn.pack(side='left', padx=5)
        
        self.reset_btn = tk.Button(
            control_frame, 
            text="🔇 RESET ALARM", 
            command=self.reset_alarm,
            bg='#c0392b', 
            fg='white', 
            font=("Arial", 14, "bold"),
            padx=30, 
            pady=8
        )
        self.reset_btn.pack(side='right', padx=5)
        
        # Sensitivity control
        sensitivity_frame = tk.Frame(self.master, bg='#34495e')
        sensitivity_frame.pack(pady=5, padx=20, fill='x')
        
        tk.Label(
            sensitivity_frame, 
            text="Motion Sensitivity:", 
            bg='#34495e', 
            fg='white',
            font=("Arial", 10)
        ).pack(side='left', padx=5)
        
        self.sensitivity_var = tk.IntVar(value=30)
        self.sensitivity_scale = tk.Scale(
            sensitivity_frame,
            from_=10, 
            to=100,
            orient='horizontal',
            variable=self.sensitivity_var,
            command=self.update_sensitivity,
            bg='#34495e',
            fg='white',
            highlightbackground='#34495e'
        )
        self.sensitivity_scale.pack(side='left', padx=10)
        
        # Status label
        self.status_var = tk.StringVar(value="System Ready - Click Start Camera")
        self.status_label = tk.Label(
            self.master,
            textvariable=self.status_var,
            font=("Arial", 12, "bold"),
            bg='#27ae60',
            fg='white',
            pady=10
        )
        self.status_label.pack(pady=10, padx=20, fill='x')
        
        # Instructions
        instructions = """
Instructions:
1. Click 'Start Camera' to begin video capture
2. Click and drag on the video to draw boundary lines
3. System will detect motion crossing boundaries
4. Use 'Reset Alarm' to stop alarm when triggered
        """
        
        instruction_label = tk.Label(
            self.master,
            text=instructions,
            font=("Arial", 10),
            bg='#34495e',
            fg='white',
            justify='left'
        )
        instruction_label.pack(pady=5, padx=20, fill='x')
        
        # Video frame
        self.video_frame = tk.Frame(self.master, bg='black', bd=3, relief='solid')
        self.video_frame.pack(pady=10, padx=20, expand=True, fill='both')
        
        self.video_label = tk.Label(self.video_frame, bg='black')
        self.video_label.pack(expand=True, fill='both')
        
        # Bind mouse events for drawing
        self.video_label.bind("<Button-1>", self.start_drawing)
        self.video_label.bind("<B1-Motion>", self.draw_line)
        self.video_label.bind("<ButtonRelease-1>", self.stop_drawing)
        
    def create_alarm_sound(self):
        """Create alarm sound using pygame"""
        try:
            # Generate alarm sound wave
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
                arr[i] = [wave * 0.3, wave * 0.3]  # Stereo
            
            # Convert to integer format
            arr = (arr * 32767).astype(np.int16)
            
            # Create sound object
            self.alarm_sound = pygame.sndarray.make_sound(arr)
            
        except Exception as e:
            print(f"Error creating alarm sound: {e}")
            self.alarm_sound = None
    
    def update_sensitivity(self, value):
        """Update motion detection sensitivity"""
        self.motion_sensitivity = int(value)
        self.motion_threshold = self.motion_sensitivity
    
    def start_camera(self):
        """Start the camera and processing thread"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            
            # Set camera resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            self.is_running = True
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.update_status("Camera Active - Draw boundary lines", '#27ae60')
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop the camera and processing"""
        self.is_running = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.video_label.config(image='')
        self.update_status("Camera Stopped", '#e74c3c')
        
        if self.is_alarm_active:
            self.reset_alarm()
    
    def camera_loop(self):
        """Main camera processing loop"""
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect motion
                motion_detected = self.detect_motion(frame)
                
                # Check boundary crossing
                if motion_detected and len(self.boundary_lines) > 0:
                    self.check_boundary_crossing(motion_detected, frame.shape)
                
                # Draw boundary lines and motion
                self.draw_overlays(frame, motion_detected)
                
                # Convert frame to display format
                self.display_frame(frame)
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                print(f"Camera loop error: {e}")
                break
    
    def detect_motion(self, frame):
        """Detect motion between frames"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return []
        
        # Calculate frame difference
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY)[1]
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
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
    
    def check_boundary_crossing(self, motion_points, frame_shape):
        """Check if motion crosses any boundary line"""
        for point in motion_points:
            for line in self.boundary_lines:
                if len(line) < 2:
                    continue
                    
                # Check if point is near any line segment
                for i in range(len(line) - 1):
                    p1 = line[i]
                    p2 = line[i + 1]
                    
                    # Scale points to frame coordinates
                    frame_h, frame_w = frame_shape[:2]
                    label_w = self.video_label.winfo_width()
                    label_h = self.video_label.winfo_height()
                    
                    if label_w > 0 and label_h > 0:
                        scale_x = frame_w / label_w
                        scale_y = frame_h / label_h
                        
                        boundary_p1 = (int(p1[0] * scale_x), int(p1[1] * scale_y))
                        boundary_p2 = (int(p2[0] * scale_x), int(p2[1] * scale_y))
                        
                        # Calculate distance from point to line segment
                        dist = self.point_to_line_distance(point, boundary_p1, boundary_p2)
                        
                        if dist < 20:  # Threshold for crossing detection
                            self.trigger_alarm()
                            return
    
    def point_to_line_distance(self, point, line_start, line_end):
        """Calculate distance from point to line segment"""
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
    
    def draw_overlays(self, frame, motion_points):
        """Draw boundary lines and motion points on frame"""
        # Draw motion points
        for point in motion_points:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)  # Red dots for motion
        
        # Draw boundary lines
        frame_h, frame_w = frame.shape[:2]
        label_w = self.video_label.winfo_width()
        label_h = self.video_label.winfo_height()
        
        if label_w > 0 and label_h > 0:
            scale_x = frame_w / label_w
            scale_y = frame_h / label_h
            
            for line in self.boundary_lines:
                if len(line) > 1:
                    for i in range(len(line) - 1):
                        p1 = (int(line[i][0] * scale_x), int(line[i][1] * scale_y))
                        p2 = (int(line[i + 1][0] * scale_x), int(line[i + 1][1] * scale_y))
                        cv2.line(frame, p1, p2, (0, 255, 0), 3)  # Green boundary lines
            
            # Draw current line being drawn
            if len(self.current_line) > 1:
                for i in range(len(self.current_line) - 1):
                    p1 = (int(self.current_line[i][0] * scale_x), int(self.current_line[i][1] * scale_y))
                    p2 = (int(self.current_line[i + 1][0] * scale_x), int(self.current_line[i + 1][1] * scale_y))
                    cv2.line(frame, p1, p2, (0, 255, 255), 2)  # Yellow current line
    
    def display_frame(self, frame):
        """Convert and display frame in tkinter"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_frame)
        
        # Resize to fit label
        label_width = self.video_label.winfo_width()
        label_height = self.video_label.winfo_height()
        
        if label_width > 1 and label_height > 1:
            pil_image = pil_image.resize((label_width, label_height), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(pil_image)
        
        # Update label
        self.video_label.config(image=photo)
        self.video_label.image = photo  # Keep a reference
    
    def start_drawing(self, event):
        """Start drawing boundary line"""
        self.is_drawing = True
        self.current_line = [(event.x, event.y)]
    
    def draw_line(self, event):
        """Continue drawing boundary line"""
        if self.is_drawing:
            self.current_line.append((event.x, event.y))
    
    def stop_drawing(self, event):
        """Finish drawing boundary line"""
        if self.is_drawing and len(self.current_line) > 1:
            self.boundary_lines.append(self.current_line.copy())
            self.update_status(f"Boundary set - {len(self.boundary_lines)} line(s) active", '#27ae60')
        
        self.is_drawing = False
        self.current_line = []
    
    def clear_boundary(self):
        """Clear all boundary lines"""
        self.boundary_lines = []
        self.current_line = []
        self.update_status("Boundary cleared - Draw new boundary", '#f39c12')
    
    def trigger_alarm(self):
        """Trigger the alarm system"""
        if self.is_alarm_active:
            return
            
        self.is_alarm_active = True
        self.update_status("🚨 BOUNDARY CROSSED! ALARM ACTIVATED! 🚨", '#c0392b')
        
        # Start alarm sound in separate thread
        if self.alarm_sound:
            self.alarm_thread = threading.Thread(target=self.play_alarm, daemon=True)
            self.alarm_thread.start()
    
    def play_alarm(self):
        """Play alarm sound in loop"""
        while self.is_alarm_active:
            try:
                if self.alarm_sound:
                    self.alarm_sound.play()
                time.sleep(0.6)  # Match the sound duration
            except Exception as e:
                print(f"Alarm sound error: {e}")
                break
    
    def reset_alarm(self):
        """Reset the alarm system"""
        self.is_alarm_active = False
        
        # Stop alarm sound
        if self.alarm_sound:
            self.alarm_sound.stop()
        
        self.update_status("System Reset - Monitoring Resumed", '#27ae60')
    
    def update_status(self, message, color):
        """Update status label"""
        self.status_var.set(message)
        self.status_label.config(bg=color)
        
        # Flash effect for alarm
        if color == '#c0392b':  # Alarm color
            self.flash_alarm()
    
    def flash_alarm(self):
        """Create flashing effect for alarm"""
        if not self.is_alarm_active:
            return
            
        # Flash between red and dark red
        current_bg = self.status_label.cget('bg')
        new_bg = '#8b0000' if current_bg == '#c0392b' else '#c0392b'
        self.status_label.config(bg=new_bg)
        
        # Schedule next flash
        self.master.after(500, self.flash_alarm)
    
    def __del__(self):
        """Cleanup when closing"""
        self.is_running = False
        if self.cap:
            self.cap.release()

def main():
    root = tk.Tk()
    app = BoundaryAlarmSystem(root)
    
    def on_closing():
        app.is_running = False
        if app.cap:
            app.cap.release()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()