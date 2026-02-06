# Real-Time Video Analysis for Abnormal Event Detection (PyTorch)

This repository implements a PyTorch-based pipeline for **real-time abnormal event detection** using the **Avenue Dataset**. The system performs **binary classification (normal vs abnormal)** from video frames and MATLAB (.mat) data, covering training, validation, testing, and result visualization.

---

## Key Features

- Avenue abnormal dataset support  
- Video (`.mp4`, `.avi`) and `.mat` file loading  
- Custom CNN (EnhancedActionNet)  
- Data augmentation and class balancing  
- MixUp, label smoothing, and OneCycleLR  
- Early stopping and best-model checkpointing  

---

## Configuration


NUM_CLASSES = 2        # Normal / Abnormal
FRAMES_PER_CLIP = 16
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 3e-4


## Model

EnhancedActionNet is a deep convolutional neural network designed for efficient video-frame classification.

Input: 3 × 224 × 224
Output: Normal vs Abnormal logits

Training and Evaluation

Loss: CrossEntropy with label smoothing

Optimizer: AdamW

Scheduler: OneCycleLR

Best model saved as best_model.pth

Evaluation includes accuracy, precision, recall, F1-score, and confusion matrices.
Training curves are saved as training_history.png.

Running
Kaggle

Upload the Avenue dataset to /kaggle/input/ and run all notebook cells.

## Local


pip install torch torchvision numpy scipy opencv-python matplotlib seaborn scikit-learn


