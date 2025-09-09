import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import requests
import cv2
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering

# Load the BLIP processor and model
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

# Initialize the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to capture an image from the webcam.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame.")
        break

    # Display the resulting frame
    cv2.imshow('Webcam', frame)

    # Wait for 'q' key to capture the image
    if cv2.waitKey(1) & 0xFF == ord('q'):
        # Convert the captured frame to a PIL image
        captured_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(captured_image)
        break

# When everything is done, release the capture
cap.release()
cv2.destroyAllWindows()

while True:
    # Ask a question about the image
    question = input("Enter your question about the image (or type 'exit' to quit): ")

    if question.lower() == 'exit':
        break


    inputs = processor(pil_image, question, return_tensors="pt")

    # Generate the answer
    out = model.generate(**inputs)
    answer = processor.decode(out[0], skip_special_tokens=True)

    print("Answer:", answer)
