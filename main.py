from ultralytics import YOLO
import os, cv2
print("starting")
# Load the pre-trained model
model = YOLO('model/best.pt')

# Define folders
input_folder = 'test_images'
output_folder = 'results'
os.makedirs(output_folder, exist_ok=True)

# Run pest detection
for file in os.listdir(input_folder):
    if file.lower().endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(input_folder, file)
        results = model.predict(source=img_path)
        annotated = results[0].plot()  # draw bounding boxes
        cv2.imwrite(os.path.join(output_folder, file), annotated)
        print(f"✅ Pest detected → saved to results/{file}")

print("All images processed successfully ✅")
