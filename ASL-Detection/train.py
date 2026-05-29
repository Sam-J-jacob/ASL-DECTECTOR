import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import SimpleASLCNN

def main():
    # Setup CLI arguments for easy configuration
    parser = argparse.ArgumentParser(description="Train a simple CNN on the ASL dataset.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for DataLoader")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for Adam optimizer")
    parser.add_argument("--quick-train", action="store_true", help="Train on a small subset of the training dataset for rapid validation on CPU")
    args = parser.parse_args()

    # Paths to dataset
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")
    train_dir = os.path.join(dataset_dir, "train")
    test_dir = os.path.join(dataset_dir, "test")

    print("Checking dataset paths...")
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print(f"Error: Dataset directories not found under {dataset_dir}!")
        print("Please ensure you have reorganized the dataset correctly.")
        return

    # 1. Preprocess and normalize images
    # We resize images to 64x64, convert to PyTorch Tensors, and normalize the pixel values
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 2. Load custom ASL dataset from folders
    print("Loading training dataset...")
    full_train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    print(f"Full training dataset loaded with {len(full_train_dataset)} images across {len(full_train_dataset.classes)} classes.")

    print("Loading test dataset...")
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)
    print(f"Test dataset loaded with {len(test_dataset)} images.")

    # Set up subset training if quick-train is specified
    if args.quick_train:
        print("\n--- QUICK TRAIN MODE ACTIVE ---")
        print("Creating a small subset (50 images per class) for rapid training on CPU...")
        subset_indices = []
        class_counts = {class_idx: 0 for class_idx in range(len(full_train_dataset.classes))}
        
        # Collect indices of first 50 samples from each class
        for idx, (_, class_idx) in enumerate(full_train_dataset.samples):
            if class_counts[class_idx] < 50:
                subset_indices.append(idx)
                class_counts[class_idx] += 1
                
        train_dataset = Subset(full_train_dataset, subset_indices)
        print(f"Subset created with {len(train_dataset)} training samples.")
    else:
        train_dataset = full_train_dataset

    # 3. Use DataLoader to batch and shuffle the dataset
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Device selection (use GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Initialize the CNN model and move to device
    model = SimpleASLCNN(num_classes=len(full_train_dataset.classes)).to(device)

    # 4. Use CrossEntropyLoss and Adam optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training Loop
    print("\nStarting training loop...")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Track loss and training accuracy
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            # Print batch progress periodically
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
                batch_loss = loss.item()
                batch_acc = (predicted == labels).sum().item() / labels.size(0) * 100
                print(f"Epoch [{epoch+1}/{args.epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] | Loss: {batch_loss:.4f} | Acc: {batch_acc:.2f}%")

        epoch_loss = running_loss / total_samples
        epoch_acc = (correct_predictions / total_samples) * 100
        print(f"--> Epoch [{epoch+1}/{args.epochs}] Complete | Average Loss: {epoch_loss:.4f} | Training Accuracy: {epoch_acc:.2f}%")

    # Save trained model weights
    model_save_path = os.path.join(os.path.dirname(__file__), "asl_cnn.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"\nTrained model weights successfully saved to: {model_save_path}")

    # 5. Test the model and Print accuracy
    print("\nTesting model on the test dataset...")
    model.eval()
    test_loss = 0.0
    correct_test = 0
    total_test = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_test += (predicted == labels).sum().item()
            total_test += labels.size(0)

    test_loss = test_loss / total_test
    test_accuracy = (correct_test / total_test) * 100
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}% ({correct_test}/{total_test} correct predictions)")

if __name__ == "__main__":
    main()
