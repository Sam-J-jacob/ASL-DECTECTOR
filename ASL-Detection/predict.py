import os
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import SimpleASLCNN

# 29 classes in alphabetical order (matching PyTorch ImageFolder ASCII sorting)
CLASS_NAMES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 
    'del', 'nothing', 'space'
]

def main():
    parser = argparse.ArgumentParser(description="Predict ASL class from an input image.")
    parser.add_argument("--image-path", type=str, required=True, help="Path to the input image file")
    parser.add_argument("--model-path", type=str, default="asl_cnn.pth", help="Path to the saved model weights (.pth)")
    args = parser.parse_args()

    # Verify image path
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found at: {args.image_path}")
        return

    # Verify model weights path
    if not os.path.exists(args.model_path):
        print(f"Error: Model weights file not found at: {args.model_path}")
        print("Please train the model first by running train.py.")
        return

    # 1. Load the input image
    try:
        image = Image.open(args.image_path).convert("RGB")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 2. Preprocess the image (same resizing and normalization as training)
    preprocess = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Preprocess image and add a batch dimension [1, 3, 64, 64]
    input_tensor = preprocess(image).unsqueeze(0)

    # Device selection (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_tensor = input_tensor.to(device)

    # 3. Instantiate model and load trained weights
    model = SimpleASLCNN(num_classes=len(CLASS_NAMES))
    
    try:
        # Load state dictionary
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.to(device)
        model.eval()  # Set model to evaluation mode
    except Exception as e:
        print(f"Error loading the model weights: {e}")
        return

    # 4. Predict the class
    print(f"Running prediction on {os.path.basename(args.image_path)}...")
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_score = confidence.item() * 100

    # 5. Output results
    print("\n------------------------------")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence_score:.2f}%")
    print("------------------------------")

if __name__ == "__main__":
    main()
