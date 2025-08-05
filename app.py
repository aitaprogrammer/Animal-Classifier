import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np

# Load the trained model
model = tf.keras.models.load_model("my_model.keras")

# Hardcoded class names for Animals-10 dataset
class_names = ["butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel"]

# Function to preprocess the image
def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")  # Ensure RGB format
    img = img.resize((224, 224))  # Resize to 224x224
    img_array = np.array(img) / 255.0  # Normalize to [0, 1]
    
    # Ensure the shape is (224, 224, 3)
    if len(img_array.shape) == 2:  # Grayscale or missing channel
        img_array = np.stack([img_array] * 3, axis=-1)  # Convert to (224, 224, 3)
    elif img_array.shape[2] != 3:  # If channels are not 3
        img_array = img_array[:, :, :3]  # Take first 3 channels if more exist
    
    # Add batch dimension to get (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Function to classify the image
def classify_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return
    
    try:
        # Preprocess and classify
        img_array = preprocess_image(file_path)
        print("Input shape:", img_array.shape)  # Debug print
        predictions = model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx] * 100

        # Display the image
        img = Image.open(file_path).resize((300, 300))  # Resize for display
        img_tk = ImageTk.PhotoImage(img)
        image_label.config(image=img_tk)
        image_label.image = img_tk  # Keep a reference to avoid garbage collection

        # Update result label
        result_label.config(
            text=f"Predicted Class: {predicted_class}\nConfidence: {confidence:.2f}%"
        )
    except Exception as e:
        messagebox.showerror("Error", f"Failed to process image: {str(e)}")

# Create the Tkinter application
root = tk.Tk()
root.title("Animal Image Classification")
root.geometry("400x600")

# Create and pack widgets
title_label = tk.Label(root, text="Animal Classifier", font=("Helvetica", 16, "bold"))
title_label.pack(pady=10)

# Image display
image_label = tk.Label(root)
image_label.pack(pady=10)

# Result display
result_label = tk.Label(root, text="Upload an image to classify", font=("Helvetica", 12))
result_label.pack(pady=10)

# Upload button
upload_button = tk.Button(root, text="Upload Image", command=classify_image, font=("Helvetica", 12))
upload_button.pack(pady=10)

# Run the application
root.mainloop()