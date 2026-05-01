# DYSARTHRIA_DETECTION
This project focuses on automatic dysarthria detection and severity analysis using deep learning on speech data from the TORGO dataset.

The system converts speech signals into **Mel Spectrogram images** and applies **transfer learning** using pretrained CNN architectures for classification.

Models evaluated:
- ResNet50
- EfficientNet-B0
- MobileNetV2

---

# Objective

The main objectives of this project are:

- Detect dysarthric speech automatically
- Analyze severity levels from speech signals
- Compare multiple deep learning architectures
- Improve classification performance using transfer learning

---

# Dataset

Dataset Used: **TORGO Dataset**

The dataset contains:
- Dysarthric speakers
- Control speakers
- Multiple recording sessions
- WAV audio recordings

Speech recordings are converted into Mel Spectrograms before training.

---

# Workflow

```text
Audio (.wav)
   ↓
Preprocessing
   ↓
Mel Spectrogram Generation
   ↓
Data Augmentation
   ↓
Transfer Learning Models
   ↓
Training & Fine-Tuning
   ↓
Evaluation & Visualization
```

---

# Preprocessing Steps

The following preprocessing steps were applied:

- Audio loading using Librosa
- Resampling
- Mel Spectrogram conversion
- Normalization
- Spectrogram image generation

---

# Data Augmentation

To improve generalization and reduce overfitting, the following augmentation techniques were used:

- Random Horizontal Flip
- Random Rotation
- Random Resized Crop
- Normalization

---

# Deep Learning Models Used

## 1. ResNet50
- Deep residual architecture
- Strong feature extraction capability
- Best performing model in this project

## 2. EfficientNet-B0
- Efficient scaling architecture
- Good balance between accuracy and efficiency

## 3. MobileNetV2
- Lightweight architecture
- Faster training and inference

---

# Transfer Learning Strategy

A two-phase transfer learning strategy was implemented.

## Phase 1 — Freeze Backbone

Initially:
- Pretrained backbone layers were frozen
- Only classifier layers were trained

Purpose:
- Preserve pretrained ImageNet features
- Prevent unstable weight updates

---

## Phase 2 — Fine Tuning

Later:
- Deeper layers were unfrozen
- Entire network fine-tuned on spectrogram data

Purpose:
- Adapt pretrained features to speech-domain patterns
- Improve classification performance

---

# Loss Function

## CrossEntropyLoss

Used for multi-class classification.

Why used:
- Standard loss function for classification tasks
- Measures prediction error between true labels and predicted probabilities

---

# Optimizer

## Adam Optimizer

Why used:
- Faster convergence
- Adaptive learning rates
- Stable training performance

---

# Hyperparameters

| Parameter | Value |
|---|---|
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Epochs | 20+ |
| Fine Tune Epochs | 10 |
| Image Size | 224 × 224 |

---

# Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

F1-score was considered especially important because the dataset contains class imbalance.

---

# Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| ResNet50 | 0.9274 | 0.9121 | 0.8940 | 0.9018 |
| EfficientNet-B0 | 0.8433 | 0.8356 | 0.7812 | 0.7976 |
| MobileNetV2 | 0.7939 | 0.7879 | 0.7089 | 0.7138 |

---

# Why ResNet50 Performed Better

ResNet50 achieved the best performance because:

- Deeper architecture captured complex speech patterns better
- Residual connections prevented vanishing gradients
- Better extraction of frequency-time representations from Mel Spectrograms
- More robust learning of subtle dysarthric characteristics

---

# Visualizations Generated

The project includes:

- Training Loss Curves
- Validation Accuracy Curves
- Confusion Matrix
- Normalized Confusion Matrix
- Model Comparison Graphs
- Sample Prediction Visualizations

---

# Technologies Used

- Python
- PyTorch
- Librosa
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

---

# Conclusion

This project demonstrates that transfer learning with deep CNN architectures can effectively classify dysarthric speech using Mel Spectrogram representations.

Among all tested models:
- ResNet50 achieved the highest performance
- EfficientNet-B0 provided a balance between speed and accuracy
- MobileNetV2 offered lightweight deployment capability

The results show that deeper residual architectures are highly effective for extracting complex speech-related features from spectrogram images.

---

# References

1. K. He et al., “Deep Residual Learning for Image Recognition,” CVPR, 2016.  
2. M. Tan and Q. Le, “EfficientNet,” ICML, 2019.  
3. F. Javanmardi et al., “Pre-trained models for dysarthria severity classification,” Speech Communication, 2024.  
4. D. P. Kingma and J. Ba, “Adam Optimizer,” ICLR, 2015.  
5. A. Vasquez-Correa et al., “Residual neural network for dysarthria severity,” Neural Networks, 2021.
