import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create output directory if it doesn't exist
output_dir = r"C:\Users\Dell\Desktop\ai course\image minupilation project\output images"
os.makedirs(output_dir, exist_ok=True)

# Load image
image = cv2.imread('example.jpg')
if image is None:
    print("Error: Could not load image 'example.jpg'")
    exit()

# Convert to grayscale
image_grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Display grayscale image
plt.imshow(image_grayscale, cmap='gray')
plt.title('Grayscale image')
plt.show()

# Crop image (make sure coordinates are within bounds)
height, width = image_grayscale.shape
start_y, end_y = max(0, 100), min(height, 300)
start_x, end_x = max(0, 200), min(width, 400)

cropped_image = image_grayscale[start_y:end_y, start_x:end_x]
plt.imshow(cropped_image, cmap='gray')
plt.title('Cropped region')
plt.show()

# Rotate image
(h, w) = image_grayscale.shape[:2]
center = (w//2, h//2)
M = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(image_grayscale, M, (w, h))
plt.imshow(rotated, cmap='gray')
plt.title('Rotated image')
plt.show()

# Adjust brightness - for grayscale image
brightness_matrix = np.ones_like(image_grayscale, dtype="uint8") * 50
brighter = cv2.add(image_grayscale, brightness_matrix)
plt.imshow(brighter, cmap='gray')
plt.title('Brighter image')
plt.show()

# Save images with proper file paths
cv2.imwrite(os.path.join(output_dir, "grayscale.jpg"), image_grayscale)
cv2.imwrite(os.path.join(output_dir, "cropped.jpg"), cropped_image)
cv2.imwrite(os.path.join(output_dir, "rotated.jpg"), rotated)
cv2.imwrite(os.path.join(output_dir, "brighter.jpg"), brighter)

print("All images saved successfully!")
cv2.destroyAllWindows()