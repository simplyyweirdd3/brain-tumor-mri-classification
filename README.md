# Brain Tumor MRI Classification Using Deep Learning

A deep learning model that classifies brain MRI scans into four categories (glioma, meningioma, pituitary, no tumor) using transfer learning with ResNet34, with Grad-CAM visualizations for model interpretability.

Built for **DATA 5100: Foundations of Data Science** at Seattle University (Fall 2025).

### Why This Matters

Brain tumor diagnosis from MRI scans requires expert radiologists and is time-sensitive. This project explores whether a convolutional neural network can reliably distinguish between tumor types from raw MRI images, and more importantly, whether we can *see* what the model is looking at when it makes a decision.

### What It Does

- Classifies brain MRI images into four categories: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**
- Uses **transfer learning** with a pretrained **ResNet34** model, fine-tuned on medical imaging data
- Implements **Grad-CAM** (Gradient-weighted Class Activation Mapping) to visualize which regions of the MRI the model focuses on during prediction
- Evaluates performance with confusion matrices and per-class accuracy metrics

### Data

The dataset is the [Brain Tumor MRI Classification](https://www.kaggle.com/) dataset from Kaggle, containing labeled MRI scans split into Training and Testing sets across four classes.

### Approach

1. **Data Preparation:** Loaded and augmented MRI images using FastAI's `ImageDataLoaders` with resizing, normalization, and standard augmentation transforms
2. **Model Training:** Fine-tuned a pretrained ResNet34 for 4 epochs using transfer learning
3. **Evaluation:** Generated confusion matrices and tracked accuracy/error rate across epochs
4. **Explainability:** Built a Grad-CAM pipeline from scratch using PyTorch hooks to extract activations and gradients from the last convolutional layer, producing heatmap overlays that show where the model "looks" on each MRI

### Key Results

- Strong classification accuracy across all four tumor categories
- Grad-CAM heatmaps confirmed the model focuses on clinically relevant regions of the MRI scans rather than background noise
- Confusion matrix showed minimal misclassification between tumor types

### Tech Stack

- **Python** (PyTorch, FastAI)
- **ResNet34** (pretrained, fine-tuned)
- **Grad-CAM** (custom implementation using PyTorch hooks)
- **scikit-learn** (confusion matrix, evaluation)
- **matplotlib**, **OpenCV** (visualization)
- **Google Colab** (GPU training environment)

### Project Structure

```
brain-tumor-mri-classification/
├── brain_tumor_mri_classification.py   # Full pipeline: training, evaluation, Grad-CAM
├── README.md
└── .gitignore
```

### How to Run

This project was built in Google Colab with GPU acceleration. To run it:

1. Upload the script to Google Colab
2. Download the Brain Tumor MRI dataset from Kaggle
3. Update the data path if needed
4. Run all cells

### Author

**Ruman Sidhu**
MS in Data Science, Seattle University
[GitHub](https://github.com/simplyyweirdd3) · [Email](mailto:rsidhu2@seattleu.edu)
