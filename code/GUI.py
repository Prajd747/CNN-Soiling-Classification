import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from tensorflow.keras.models import load_model


# Load pre-trained model
model = load_model('resnet_model.h5')

# Define class names
class_names = ['bird droppings', 'clean', 'dirt', 'dust', 'snow']


# Create GUI
class ImageClassifierGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Soiling Detector")
        self.master.geometry("600x400")
        self.master.resizable(width=False, height=False)

        # Create header label
        header_label = tk.Label(
            self.master,
            text="Soiling Detector",
            font=("Helvetica", 24),
            padx=10,
            pady=20
        )
        header_label.pack(side="top", fill="x")

        # Create input button
        input_frame = tk.Frame(self.master)
        input_frame.pack(padx=10, pady=20, fill="x")

        input_label = tk.Label(input_frame, text="Select an Image:")
        input_label.pack(side="left")

        self.input_button = tk.Button(
            input_frame,
            text="Browse...",
            font=("Helvetica", 10),
            padx=10,
            pady=5,
            command=self.load_image
        )
        self.input_button.pack(side="left", padx=10)

        # Create image display
        image_frame = tk.Frame(self.master, bg="#f0f0f0", bd=1, relief="solid")
        image_frame.pack(padx=10, pady=20, fill="both", expand=True)

        self.image_label = tk.Label(image_frame, bg="#f0f0f0")
        self.image_label.pack(padx=20, pady=20)

        # Create output display
        output_frame = tk.Frame(self.master)
        output_frame.pack(padx=10, pady=20, fill="x")

        output_label = tk.Label(output_frame, text="Output Class:", font=("Helvetica", 12))
        output_label.pack(side="left")

        self.output_class = tk.Label(
            output_frame,
            text="",
            font=("Helvetica", 12),
            padx=10,
            pady=5,
            fg="#ffffff",
            bg="#4c4c4c",
            borderwidth=1,
            relief="solid",
        )
        self.output_class.pack(side="left")
        
        # Create camera button
        camera_frame = tk.Frame(self.master)
        camera_frame.pack(padx=10, pady=20, fill="x")

        camera_label = tk.Label(camera_frame, text="Camera:")
        camera_label.pack(side="left")

        self.camera_button = tk.Button(
            camera_frame,
            text="Open Camera",
            font=("Helvetica", 10),
            padx=10,
            pady=5,
            command=self.open_camera
        )
        self.camera_button.pack(side="left", padx=10)

        # Existing code

    def open_camera(self):
        # Open camera window
        camera_window = tk.Toplevel(self.master)
        camera_window.title("Camera Output")
        camera_window.geometry("600x600")

        # Create "take picture" button
        take_picture_button = tk.Button(
            camera_window,
            text="Take Picture",
            font=("Helvetica", 10),
            padx=10,
            pady=5,
            command=lambda: self.capture_image(cap)
        )
        take_picture_button.pack(side="bottom", padx=10, pady=10)

        # Create video stream display
        video_frame = tk.Frame(camera_window, bg="#f0f0f0", bd=1, relief="solid")
        video_frame.pack(padx=20, pady=20)

        # Start capturing video stream
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error opening camera")

        # Update video stream display
        def update_video_stream():
            ret, frame = cap.read()
            if ret:
                frame_resized = cv2.resize(frame, (640, 480))
                frame_resized = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                frame_tk = ImageTk.PhotoImage(Image.fromarray(frame_resized))
                video_label.config(image=frame_tk)
                video_label.image = frame_tk
                video_label.after(1, update_video_stream)
            else:
                cap.release()

        # Create video stream label
        video_label = tk.Label(video_frame, bg="#f0f0f0")
        video_label.pack(padx=20, pady=20)

        # Start updating video stream
        update_video_stream()

    # Function to capture an image from the live camera video stream
    def capture_image(self, cap):
        ret, frame = cap.read()
        if ret:
            # Save image to file
            image_path = "image.jpg"
            cv2.imwrite(image_path, frame)

            # Load and display image
            self.load_image()

        else:
            cap.release()


    def load_image(self):
        # Load image from file
        image_path = filedialog.askopenfilename()
        if image_path:
            image = cv2.imread(image_path)

            # Resize and preprocess image
            image_resized = cv2.resize(image, (100, 100))
            image = np.expand_dims(image_resized, axis=0)

            # Make prediction and update output display
            pred = model.predict(image)
            output_class = class_names[np.argmax(pred)]
            self.output_class.config(text=output_class)

            # Display image
            image = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
            image = ImageTk.PhotoImage(image)
            self.image_label.config(image=image)
            self.image_label.image = image


# Create main window and run GUI
if __name__ == "__main__":
    root = tk.Tk()
    root.configure(background="#ffffff")
    app = ImageClassifierGUI(root)
    root.mainloop()