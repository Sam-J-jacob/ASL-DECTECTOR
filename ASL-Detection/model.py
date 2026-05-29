import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleASLCNN(nn.Module):
    """
    A simple, beginner-friendly Convolutional Neural Network (CNN) for ASL classification.
    Expects 3-channel (RGB) images of size 64x64.
    """
    def __init__(self, num_classes=29):
        super(SimpleASLCNN, self).__init__()
        
        # Convolutional Block 1
        # Input: 3 x 64 x 64 -> Output: 32 x 64 x 64
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        # Max Pooling reduces dimensions: 32 x 64 x 64 -> 32 x 32 x 32
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Convolutional Block 2
        # Input: 32 x 32 x 32 -> Output: 64 x 32 x 32
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        # Max Pooling reduces dimensions: 64 x 32 x 32 -> 64 x 16 x 16
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Convolutional Block 3
        # Input: 64 x 16 x 16 -> Output: 128 x 16 x 16
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        # Max Pooling reduces dimensions: 128 x 16 x 16 -> 128 x 8 x 8
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully Connected (Dense) Layers
        # Flat vector size: 128 channels * 8 width * 8 height = 8192 features
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        # Dropout layer to help prevent overfitting
        self.dropout = nn.Dropout(p=0.5)
        # Final output layer mapping to class logits
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Apply Conv -> ReLU -> Pool for each block
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        
        # Flatten the features for the fully connected layers
        x = x.view(-1, 128 * 8 * 8)
        
        # Fully connected layer with ReLU activation
        x = F.relu(self.fc1(x))
        # Apply dropout during training
        x = self.dropout(x)
        # Output classification logits
        x = self.fc2(x)
        
        return x

if __name__ == "__main__":
    # Simple check to verify the model forward pass and output shape
    model = SimpleASLCNN(num_classes=29)
    sample_input = torch.randn(1, 3, 64, 64)
    sample_output = model(sample_input)
    print("Model initialized successfully!")
    print(f"Sample Input Shape: {sample_input.shape}")
    print(f"Sample Output Shape (logits): {sample_output.shape}")
