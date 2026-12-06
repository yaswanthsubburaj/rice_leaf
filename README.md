# Rice Leaf Disease Detection

A deep-learning image-classification project that compares a custom Convolutional Neural Network (CNN), a CNN with data augmentation, and transfer learning with MobileNetV2 to classify rice leaf images into three disease categories.

## Project objective

The goal is to classify rice leaf images into:

- **Bacterial leaf blight**
- **Brown spot**
- **Leaf smut**

The notebook explores image inspection and preprocessing, model training, evaluation, and prediction on individual images.

## Dataset

The notebook was run with a dataset containing **119 images**:

| Class | Number of images |
|---|---:|
| Bacterial leaf blight | 40 |
| Brown spot | 40 |
| Leaf smut | 39 |
| **Total** | **119** |

The original ZIP contained 39 Leaf Smut images, rather than the expected 40. 

### Data preparation

The notebook:

1. Extracts the uploaded ZIP archive.
2. Inspects image dimensions, channels, formats, and file validity.
3. Converts images to RGB.
4. Resizes images to **224 × 224** using `PIL.ImageOps.pad()`, preserving aspect ratio with padding.
5. Converts the images to NumPy arrays and scales pixel values to the range **0–1** for the custom CNN models.
6. Encodes the three class labels and creates stratified training, validation, and test splits.

The split contains 83 training images, 18 validation images, and 18 test images.

## Models

Three approaches are compared:

1. **Custom CNN** — a CNN built with convolution, max-pooling, dense, and dropout layers.
2. **CNN with data augmentation** — the custom CNN approach with random flipping, rotation, zoom, and translation applied during training.
3. **MobileNetV2 transfer learning** — ImageNet-pretrained MobileNetV2 used as a frozen feature extractor, followed by Global Average Pooling and a three-class Softmax output layer.

Early stopping monitors validation loss and restores the best weights.

## Results

The following are the recorded results from the notebook's original execution. Training results can vary between runs.

| Model | Test accuracy | Weighted precision | Weighted recall | Weighted F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 61.11% | 73.81% | 61.11% | 56.00% |
| CNN with data augmentation | 38.89% | 46.67% | 38.89% | 28.57% |
| MobileNetV2 transfer learning | **83.33%** | **86.11%** | **83.33%** | **83.02%** |

MobileNetV2 achieved the strongest test performance in this experiment and was selected as the final model.

> **Important limitation:** The test set contains only 18 images. These scores are preliminary and should not be treated as evidence of reliable real-world performance. Evaluation on a larger, independent dataset is needed.

## Repository contents

```text
.
├── RiceLeaf_disease_detection.ipynb
├── README.md
└── requirements.txt
```

## Getting started

### 1. Clone the repository

```bash
git clone <this-repository-url>
cd <your-repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Dataset & Sample Predictions

The dataset and sample prediction images are hosted on Google Drive because of their file size.

📂 **[Download Dataset & Sample Predictions](https://drive.google.com/drive/folders/1W9q2M-s4xj5OwSjGtGZ5w4tupQcpuDvN?usp=drive_link)**

The Google Drive folder contains:

### 1. Dataset
- Rice Leaf Disease dataset (ZIP format).
- Three disease categories:
  - Bacterial Leaf Blight
  - Brown Spot
  - Leaf Smut

### 2. Sample Predictions

The folder also contains sample prediction images for all three disease categories:

- Bacterial Leaf Blight
- Brown Spot
- Leaf Smut

These images demonstrate the classification results produced by the trained MobileNetV2 model.

**Note:** Download and extract the dataset before running the Jupyter Notebook.)**

The Google Drive folder contains:

### 1. Dataset
- Rice Leaf Disease dataset (ZIP format).
- Three disease categories:
  - Bacterial Leaf Blight
  - Brown Spot
  - Leaf Smut

### 2. Sample Predictions

The folder also contains sample prediction images for all three disease categories:

- Bacterial Leaf Blight
- Brown Spot
- Leaf Smut

These images demonstrate the classification results produced by the trained MobileNetV2 model.

**Note:** Download and extract the dataset before running the Jupyter Notebook.

### 5. Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `RiceLeaf_disease_detection.ipynb` and run the cells from top to bottom.

For MobileNetV2, the notebook loads pretrained ImageNet weights. An internet connection may be required the first time those weights are downloaded.

## Making sample predictions

The notebook includes a `predict_images()` function for predicting disease classes from image paths using the trained MobileNetV2 model. Update the example image paths in the notebook to point to image files available in your environment.

## Technologies used

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy and Pandas
- Matplotlib and Seaborn
- Pillow (PIL)
- Scikit-learn
- Joblib
- Jupyter Notebook / Google Colab

## Notes

- The notebook sets random seeds, but deep-learning results may still vary depending on the environment and execution.
- The notebook's sample prediction paths use Google Colab-style `/content/` paths and must be changed when running locally.
- The notebook uses Google Colab utilities for dataset upload and model download. Those utilities are provided by Colab and are not included in `requirements.txt`.
- The notebook saves the selected model and label encoder in a `rice_leaf.pkl` file using Joblib. 
