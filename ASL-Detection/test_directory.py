import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import SimpleASLCNN
from predict import CLASS_NAMES

def main():
    # Paths setup
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.abspath(os.path.join(base_dir, "..", "asl_alphabet_test"))
    model_path = os.path.join(base_dir, "asl_cnn.pth")
    
    print(f"Test Directory: {test_dir}")
    print(f"Model Path: {model_path}")
    
    if not os.path.exists(test_dir):
        print(f"Error: Test directory not found at {test_dir}")
        return
        
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        return

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Load model
    model = SimpleASLCNN(num_classes=len(CLASS_NAMES))
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    # Image preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Find test files
    files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    files.sort()
    
    if not files:
        print("No image files found in the test directory.")
        return

    correct_predictions = 0
    total_files = len(files)
    
    print(f"{'Image File':<20} | {'True Class':<10} | {'Predicted':<10} | {'Confidence':<10} | {'Status':<8}")
    print("-" * 68)
    
    results = []
    for filename in files:
        # Extract true class name from filename (e.g., "A_test.jpg" -> "A")
        true_class = filename.split('_')[0]
        if true_class == 'del':
            pass # keep as 'del' or map to 'del'
            
        img_path = os.path.join(test_dir, filename)
        
        try:
            image = Image.open(img_path).convert("RGB")
            input_tensor = preprocess(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = F.softmax(logits, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                
            predicted_class = CLASS_NAMES[predicted_idx.item()]
            confidence_score = confidence.item() * 100
            
            # Match check (case insensitive for safety, but class names are capitalized)
            is_correct = (predicted_class.lower() == true_class.lower())
            if is_correct:
                correct_predictions += 1
                status = "CORRECT"
            else:
                status = "WRONG"
                
            print(f"{filename:<20} | {true_class:<10} | {predicted_class:<10} | {confidence_score:.2f}% | {status:<8}")
            results.append((filename, true_class, predicted_class, confidence_score, status))
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # Print summary
    accuracy = (correct_predictions / total_files) * 100
    print("-" * 68)
    print(f"Total Images: {total_files}")
    print(f"Correct Predictions: {correct_predictions}")
    print(f"Accuracy on asl_alphabet_test: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
