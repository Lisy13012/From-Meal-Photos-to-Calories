# Project Overview: Calorie Prediction from Meal Images

This repository contain the core components of our calorie prediction system built on the Nutrition5k dataset.  
Below is a concise explanation of the purpose of each main file.

## 1. `train_baseline.py` — Baseline MLP Model (OralNet)
Implement a simple fully connected network trained on flattened 96×96 images.

Responsibilities:
- Loads flattened image tensors  
- Trains an MLP using Swish activations  
- Evaluates metrics (MAE, RMSE, R², top‑5 bin accuracy)  
- Saves best model and training curves  

Serve as a benchmark to compare against the CNN model.

## 2. `train_CNN.py`  Training Script for Attention‑Based CNN
Train the main model using a ResNet‑34 backbone combined with a spatial attention module. Uses `attention_module.py` and `data_augmentation.py`.

Main tasks:
- Builds train/validation splits  
- Loads and preprocesses images at 224x224  
- Trains with normalized MSE loss, AdamW, One‑Cycle LR, gradient clipping, and early stopping  
- Uses AMP (mixed precision) when available  
- Saves the best model, logs, and training plots  

This is the highest‑performing model in the project.

## 3. `attention_module.py`  Spatial Attention Block
Define the spatial attention module used inside the CNN model.  
It highlights important regions of the image (e.g., calorie-dense areas like meat or sauces) before the regression step.

- Processes feature maps from ResNet-34  
- Produces a 1‑channel spatial attention mask  
- Multiplies the mask with extracted features to focus on relevant zones  


## 4. `data_augmentation.py`  Rotation-Based Training Augmentation
Implement **train only** image augmentation.

- Loads training metadata  
- Applies rotations (90°, 180°, 270°)  
- Saves augmented images in a structured output directory  
- Generates an updated CSV including all augmented samples  

