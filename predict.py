import os
from PIL import Image
import torchvision.transforms.functional as TF
import numpy as np
import torch
import pandas as pd
import torch.nn as nn
from torchvision import transforms, models

# Load the disease information
disease_info = pd.read_csv('disease_info.csv', encoding='cp1252')

# Initialize the ResNet50 model
num_classes = 39  # Adjust based on your dataset
model = models.resnet50()
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load("ResNet50.pt"))
model.eval()

# Define the transformation for input images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image):
    try:
        # Preprocess the image
        img = Image.open(image)
        img = transform(img)

        # Make a prediction
        with torch.no_grad():
            output = model(img.unsqueeze(0))
            predicted_class = torch.argmax(output)

        return predicted_class.item()

    except Exception as e:
        print(f"Error: {str(e)}")
        return None

def display_result(image_path):
    pred = predict(image_path)  # Call the predict function here
    if pred is not None:
        title = disease_info['disease_name'][pred]
        description = disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]

        # Print results to terminal
        print(f"Disease Predicted: {title}")
        print(f"Description: {description}")
        print(f"Prevention Steps: {prevent}")
        print(f"Image URL: {image_url}")
    else:
        print("Prediction failed.")

if __name__ == '__main__':
    # Specify the path to your image file
    image_path = "C:/Users/Suzane/Downloads/Final-Year-Project/GreenWatch-Disease-Prediction-test/App/static/uploads/Alternaria Leaf resized.jpg"
    display_result(image_path)
