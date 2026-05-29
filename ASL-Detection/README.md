# American Sign Language (ASL) Image Classification

A simple, beginner-friendly image classification project built in PyTorch to detect and classify American Sign Language (ASL) hand gestures into one of 29 categories:
- A-Z
- SPACE
- DELETE (represented as `del`)
- NOTHING (represented as `nothing`)

## Project Structure

```text
ASL-Detection/
│
├── dataset/
│   ├── train/          # Subfolders named A-Z, del, nothing, space with training images
│   └── test/           # Subfolders named A-Z, del, nothing, space with test images
│
├── model.py            # Simple PyTorch CNN architecture
├── train.py            # Training pipeline (loads data, trains CNN, tests accuracy, saves model)
├── predict.py          # Script to run inference/prediction on single image files
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation (this file)
```

## Requirements

Ensure Python is installed on your system. To install all required libraries, run:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The dataset is organized using subfolders under `dataset/train` and `dataset/test` for each class:
- `dataset/train/A/...`
- `dataset/test/A/...`

## Training the Model

To train the model, run `train.py`. The script will automatically train the CNN, evaluate its performance on the test dataset, and save the final weights to `asl_cnn.pth`.

### 1. Training on a GPU/CPU (Full Dataset)
To train on the complete dataset:
```bash
python train.py --epochs 5 --batch-size 64 --lr 0.001
```

### 2. Fast Training Mode (For CPU Verification)
Because training 58,000+ images on a CPU takes a long time, the script features a `--quick-train` mode. This trains the model on a tiny subset (50 images per class) so it completes within a minute on CPU:
```bash
python train.py --epochs 2 --batch-size 32 --quick-train
```

## Running Predictions

Once the model is trained and `asl_cnn.pth` is saved, you can predict the class label of any input image. 

Run `predict.py` and pass the path to the target image:
```bash
python predict.py --image-path dataset/test/A/A_test.jpg
```

Example Output:
```text
Running prediction on A_test.jpg...

------------------------------
Predicted Class: A
Confidence: 94.21%
------------------------------
```
