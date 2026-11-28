# Pneumonia Classification from Chest X-Rays Using Deep Learning

![Python](https://img.shields.io/badge/Python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Task](https://img.shields.io/badge/Task-Image%20Classification-green)
![Dataset](https://img.shields.io/badge/Dataset-MedMNIST-purple)

A convolutional neural network (CNN) for binary classification of pediatric chest X-rays using the PneumoniaMNIST dataset. This project investigates medical image classification through class-imbalance handling, validation-based model selection, decision threshold optimization, and explainable AI.

The model achieves **96.63% accuracy** and **0.9914 ROC-AUC** on 624 held-out test images.

📄 **Full report:** [report/Pneumonia_CNN_Report.pdf](report/Pneumonia_CNN_Report.pdf)

![Grad-CAM Visualizations](figs/predictions.png)

*Predictions on unseen test X-rays (green = correct, red = error) with Grad-CAM heat maps showing the regions that drove each decision.*

## Overview

Pneumonia remains a significant global health challenge, particularly among young children. Automated medical image classification offers a potential approach to supporting clinical screening and prioritizing cases for specialist review.

This project explores the development and evaluation of a custom CNN trained from scratch to distinguish between normal chest X-rays and chest X-rays labeled as pneumonia.

The primary objectives are to:

- Develop a CNN for binary medical image classification.
- Address class imbalance through weighted loss functions.
- Evaluate performance beyond conventional accuracy metrics.
- Investigate sensitivity–specificity trade-offs through threshold optimization.
- Examine model predictions using Grad-CAM visualizations.
- Establish a reproducible training and evaluation workflow.

## Key Results

| Metric | Test Performance (threshold 0.50) |
|---|---:|
| Accuracy | 96.63% |
| ROC-AUC | 0.9914 |
| Sensitivity | 97.44% |
| Specificity | 95.30% |
| Precision | 97.19% |
| F1 Score | 0.9731 |
| Correct Predictions | 603 / 624 |
| Trainable Parameters | 1,177,650 |

All reported test metrics are calculated on held-out images excluded from model training and validation-based model selection.

## Dataset

The project uses [PneumoniaMNIST](https://medmnist.com/), part of the MedMNIST biomedical image classification benchmark.

The dataset originates from the pediatric chest X-ray collection introduced by Kermany et al. (2018).

### Dataset Characteristics

| Property | Description |
|---|---|
| Total Images | 5,856 |
| Image Resolution | 128 × 128 |
| Channels | 1 (Grayscale) |
| Classes | Normal, Pneumonia |
| Training Images | 4,708 |
| Validation Images | 524 |
| Test Images | 624 |

### Class Distribution

| Split | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| Training | 1,214 | 3,494 | 4,708 |
| Validation | 135 | 389 | 524 |
| Testing | 234 | 390 | 624 |
| Total | 1,583 | 4,273 | 5,856 |

The official dataset splits are preserved throughout the experiment. Normalization statistics are calculated exclusively from the training set.

### Sample Images

![Dataset Samples](figs/samples.png)

## Model Architecture

The model is a custom VGG-inspired CNN implemented in PyTorch and trained from randomly initialized weights.

It consists of a convolutional stem, four convolutional blocks, global average pooling, dropout, and a fully connected classification layer.

| Layer | Output Dimensions |
|---|---|
| Input | 1 × 128 × 128 |
| Convolutional Stem | 16 × 64 × 64 |
| Convolutional Block 1 | 32 × 32 × 32 |
| Convolutional Block 2 | 64 × 16 × 16 |
| Convolutional Block 3 | 128 × 8 × 8 |
| Convolutional Block 4 | 256 × 4 × 4 |
| Global Average Pooling | 256 |
| Dropout | 256 |
| Fully Connected Layer | 2 |

Each convolutional block contains:

- Two 3 × 3 convolutional layers.
- Batch normalization.
- ReLU activation.
- 2 × 2 max pooling.

**Total trainable parameters:** 1,177,650.

## Training Methodology

### Hyperparameters

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Maximum Learning Rate | 0.001 |
| Learning Rate Scheduler | OneCycleLR |
| Batch Size | 64 |
| Epochs | 20 |
| Weight Decay | 0.0001 |
| Dropout | 0.4 |
| Label Smoothing | 0.05 |
| Random Seed | 42 |
| Model Selection Metric | Validation ROC-AUC |

### Class Imbalance

Approximately 74.2% of the training images belong to the pneumonia class.

To account for this imbalance, the training objective uses class-weighted cross-entropy with inverse-frequency class weights:

- Normal: approximately 1.94
- Pneumonia: approximately 0.67

This increases the relative contribution of minority-class examples to the training objective.

### Data Augmentation

The following transformations are applied exclusively during training:

- Random rotation of ±10 degrees.
- Random translation of up to 8%.
- Random scaling between 0.9× and 1.1×.
- Brightness adjustment of ±20%.
- Contrast adjustment of ±20%.

Horizontal flipping is excluded to preserve anatomical orientation.

Validation and test images receive deterministic preprocessing without random augmentation.

## Training Performance

The model was trained for 20 epochs. The checkpoint from epoch 18 was selected based on the highest validation ROC-AUC of **0.9975**.

![Training Curves](figs/curves.png)

The learning curves illustrate training convergence, fluctuations in threshold-dependent validation accuracy, and the comparatively stable improvement in validation ROC-AUC.

## Evaluation

Performance is evaluated using accuracy, precision, sensitivity, specificity, F1 score, and ROC-AUC.

### ROC Curve

![ROC Curve](figs/roc.png)

The model achieves a held-out ROC-AUC of **0.9914**, demonstrating strong discrimination between the two classes within the benchmark dataset.

### Decision Threshold Optimization

In medical screening applications, false negatives and false positives may have different consequences.

The default classification threshold of 0.50 is compared with an alternative threshold selected exclusively on the validation set by maximizing Youden's J statistic.

| Metric | Default Threshold (0.50) | Validation-Tuned Threshold (0.2315) |
|---|---:|---:|
| Accuracy | 96.63% | 96.15% |
| Sensitivity | 97.44% | 98.97% |
| Specificity | 95.30% | 91.45% |
| Precision | 97.19% | 95.07% |
| F1 Score | 0.9731 | 0.9698 |
| ROC-AUC | 0.9914 | 0.9914 |
| False Negatives | 10 | 4 |
| False Positives | 11 | 20 |

The validation-tuned threshold reduces missed pneumonia cases by **60%**, from 10 to 4, while increasing false-positive predictions from 11 to 20.

This demonstrates how threshold selection can influence the operational behavior of a classifier without changing its learned parameters.

### Confusion Matrices

![Confusion Matrices](figs/confusion.png)

### Prediction Distribution

![Probability Distribution](figs/prob_hist.png)

The predicted pneumonia scores show substantial separation between the two classes. These scores should not, however, be interpreted as calibrated clinical probabilities without additional calibration analysis.

## Explainable AI: Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize spatial regions associated with the model's predictions.

The visualization includes correctly classified examples, false-positive predictions, and false-negative predictions.

![Grad-CAM Visualizations](figs/predictions.png)

Grad-CAM provides qualitative insight into model behavior and supports exploratory error analysis.

These visualizations do not establish clinical validity or confirm that the model has identified medically meaningful abnormalities. Such conclusions would require expert radiological evaluation.

## Repository Structure

```text
pneumonia-cnn/
├── README.md
├── requirements.txt
├── .gitignore
├── train.py
├── evaluate.py
├── best_model.pt
├── history.json
├── train_log.txt
├── test_log.txt
├── test_metrics.json
├── sample_predictions.json
└── figs/
    ├── samples.png
    ├── curves.png
    ├── confusion.png
    ├── roc.png
    ├── predictions.png
    └── prob_hist.png
```

## Installation and Reproduction

### 1. Clone the Repository

```bash
git clone https://github.com/OChidubem/pneumonia-cnn.git
cd pneumonia-cnn
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Download the Dataset

```bash
mkdir -p data
```

```bash
python -c "from medmnist import PneumoniaMNIST; [PneumoniaMNIST(split=s, download=True, root='data', size=128) for s in ['train','val','test']]"
```

The dataset is downloaded directly from its source and is intentionally excluded from version control.

On macOS with the python.org installer, the download may fail with `CERTIFICATE_VERIFY_FAILED`. Run `open "/Applications/Python 3.12/Install Certificates.command"` once, or download the file directly:

```bash
curl -L -o data/pneumoniamnist_128.npz "https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1"
```

### 5. Train the Model

```bash
python train.py --epochs 20
```

Training takes about 13 minutes on a 2-core CPU; no GPU is required.

> **Note:** training overwrites the included `best_model.pt`. Run `git restore best_model.pt` to recover the original checkpoint.

Training produces:

- `best_model.pt`: checkpoint selected using validation ROC-AUC.
- `history.json`: epoch-level training and validation metrics.

### 6. Evaluate the Model

```bash
python evaluate.py
```

Evaluation generates test metrics, individual predictions, confusion matrices, learning curves, ROC curves, and Grad-CAM visualizations.

The repository also includes the previously trained checkpoint, allowing evaluation without retraining after the dataset has been downloaded.

Results may vary across hardware, dependency versions, and computational environments.

## Limitations

Although the model demonstrates strong benchmark performance, several limitations remain:

- The dataset represents pediatric patients from a single medical institution.
- Generalization to adult patients and other healthcare institutions has not been established.
- Resizing images to 128 × 128 may remove clinically relevant details.
- Binary classification does not distinguish bacterial from viral pneumonia.
- Results are based on a single training run.
- No external clinical validation has been performed.
- Grad-CAM visualizations provide approximate explanations rather than definitive clinical localization.

## Future Research

Potential extensions of this work include:

- Multi-seed experiments to quantify performance variability.
- Controlled ablation studies of augmentation and class weighting.
- Evaluation under distribution shift.
- Probability calibration and uncertainty estimation.
- Transfer learning with pretrained architectures.
- External dataset validation.
- Analysis of robustness across imaging resolutions.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- Matplotlib
- MedMNIST

## References

1. Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122–1131.  
   https://doi.org/10.1016/j.cell.2018.02.010

2. Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data, 10*, 41.  
   https://arxiv.org/abs/2110.14795

3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.  
   https://arxiv.org/abs/1610.02391

4. Smith, L. N., & Topin, N. (2019). Super-convergence: Very fast training of neural networks using large learning rates.  
   https://arxiv.org/abs/1708.07120

5. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.  
   https://arxiv.org/abs/1711.05101

## Author

**Chidubem Okoye**

Computer Science | St. Cloud State University

Research interests: machine learning reliability, computer vision, model evaluation, and dependable intelligent systems.

[GitHub Profile](https://github.com/OChidubem)

## Acknowledgments

This project was developed as part of the CSCI 441/541 Neural Networks research assignment at St. Cloud State University.

Acknowledgment is given to the MedMNIST contributors and the original chest X-ray dataset authors for making their datasets available for research.

## Disclaimer

This project is intended exclusively for educational and research purposes. It is not a clinically validated diagnostic system and must not be used to make medical decisions or replace professional medical judgment.
