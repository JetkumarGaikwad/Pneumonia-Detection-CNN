import argparse
import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import time
from model import get_model

def apply_clahe(image):
    img_np = np.array(image)
    if len(img_np.shape) == 3:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_np)
    
    img_clahe = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(img_clahe)

def preprocess_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image = apply_clahe(image)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return transform(image).unsqueeze(0)

def main(args):
    start_time = time.time()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = get_model(model_name=args.model, pretrained=False)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded weights from {args.model_path}")
    except FileNotFoundError:
        print(f"Error: Model weights not found at {args.model_path}")
        return
        
    model = model.to(device)
    model.eval()
    
    # Preprocess image
    try:
        img_tensor = preprocess_image(args.image_path).to(device)
    except FileNotFoundError:
        print(f"Error: Image not found at {args.image_path}")
        return
        
    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.sigmoid(output).item()
        
    end_time = time.time()
    inference_time = (end_time - start_time) * 1000
    
    prediction = "Pneumonia" if prob >= 0.5 else "Non-Pneumonia"
    
    print("\n--- Inference Results ---")
    print(f"Image:       {args.image_path}")
    print(f"Prediction:  {prediction}")
    print(f"Probability: {prob:.4f} ({(prob*100):.2f}%)")
    print(f"Time Taken:  {inference_time:.2f} ms")
    
    if inference_time > 500:
        print("Note: Inference time exceeded 500ms target.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pneumonia Detection Inference")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input X-ray image")
    parser.add_argument("--model_path", type=str, default="models/best_model.pth")
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "densenet121", "densenet169"])
    
    args = parser.parse_args()
    main(args)
