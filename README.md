# Bird Species Classification Using Machine Learning

A comparative study of traditional machine learning algorithms for automated bird species classification using transfer learning and the CUB-200-2011 dataset.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)
- [Contact](#contact)

## 🔍 Overview

This project investigates the application of traditional machine learning algorithms for automated bird species classification. By combining transfer learning with classical ML techniques, we achieve competitive performance without the need for training deep neural networks from scratch.

**Key Highlights:**
- 🎯 **86.1% accuracy** using SVM with RBF kernel
- 🚀 Transfer learning with pre-trained ResNet18
- 📊 Comparative analysis of Naive Bayes, SVM, and Logistic Regression
- 🔬 Dimensionality reduction using PCA (512 → 30 dimensions)
- ⚡ Fast training times (< 1 second for most models)

## ✨ Features

- **Transfer Learning**: Utilizes pre-trained ResNet18 for robust feature extraction
- **Dimensionality Reduction**: PCA implementation reducing features by 94% while retaining 65% variance
- **Multiple Classifiers**: Comparison of three classical ML algorithms
- **Comprehensive Evaluation**: Includes accuracy, precision, recall, F1-score, and cross-validation
- **Visualization**: EDA notebooks with confusion matrices and performance plots
- **Reproducible**: Fixed random seeds and stratified splits ensure consistent results

## 📊 Dataset

**CUB-200-2011 (Caltech-UCSD Birds-200-2011)**

- **Species**: 30 bird species (subset of original 200)
- **Images per species**: 60
- **Total images**: 1,800
- **Split**: 70% train / 20% validation / 10% test
- **Classes**: Balanced representation across all species

### Sample Species
- Black-footed Albatross
- Indigo Bunting
- Scarlet Tanager
- Belted Kingfisher
- American Goldfinch
- And 25 more...

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/bird_project.git
cd bird_project
```

2. **Create virtual environment**
```bash
python -m venv bird_project_env
source bird_project_env/bin/activate  # On Windows: bird_project_env\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download the dataset**
- Download CUB-200-2011 from [official source](http://www.vision.caltech.edu/datasets/cub_200_2011/)
- Extract to `data/CUB_200_2011/`

## 📁 Project Structure

```
bird_project/
├── data/
│   └── CUB_200_2011/           # Dataset directory
│       ├── images/
│       └── attributes.txt
├── notebooks/
│   ├── exploratory_data_analysis_eda.ipynb
│   └── model_training.ipynb
├── outputs/
│   ├── eda/                    # EDA visualizations
│   ├── features/               # Extracted features
│   ├── models/                 # Trained models
│   └── processed_data/         # Train/val/test splits
│       ├── train/
│       ├── val/
│       └── test/
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration settings
│   ├── data_prep.py            # Dataset preparation
│   ├── data_utils.py           # Data utility functions
│   └── feature_extract.py      # Feature extraction
├── app.py                      # Main application
├── README.md
└── requirements.txt
```

## 🚀 Usage

### 1. Data Preparation
```bash
python src/data_prep.py
```
This script:
- Selects 30 species with ≥60 images
- Creates balanced train/val/test splits
- Saves processed data to `outputs/processed_data/`

### 2. Feature Extraction
```bash
python src/feature_extract.py
```
This script:
- Loads pre-trained ResNet18
- Extracts 512-dimensional features
- Applies PCA for dimensionality reduction
- Saves features to `outputs/features/`

### 3. Model Training
Open and run `notebooks/model_training.ipynb` to:
- Train Naive Bayes, SVM, and Logistic Regression
- Evaluate model performance
- Generate confusion matrices
- Compare results

### 4. Exploratory Data Analysis
Open `notebooks/exploratory_data_analysis_eda.ipynb` to explore:
- Dataset statistics
- Image dimensions analysis
- Species distribution
- Sample visualizations

## 🔬 Methodology

### Pipeline Overview
```
Images → ResNet18 Feature Extraction → PCA Reduction → Classical ML Classifiers → Predictions
```

### Steps
1. **Data Preparation**: Stratified 70-20-10 split with balanced classes
2. **Feature Extraction**: Pre-trained ResNet18 (frozen weights)
3. **Preprocessing**: Standardization (z-score normalization)
4. **Dimensionality Reduction**: PCA (512 → 30 components)
5. **Classification**: Three traditional ML algorithms
6. **Evaluation**: Multiple metrics and cross-validation

### Algorithms Compared

| Algorithm | Hyperparameters | Training Time |
|-----------|----------------|---------------|
| **Naive Bayes** | var_smoothing=1e-6 | < 10ms |
| **SVM** | kernel='rbf', C=0.1, gamma='scale' | ~540ms |
| **Logistic Regression** | C=0.0001, penalty='l2', solver='lbfgs' | < 10ms |

## 📈 Results

### Model Performance

| Model | Test Accuracy | Precision | Recall | F1-Score | Overfitting Gap |
|-------|--------------|-----------|--------|----------|-----------------|
| **SVM (RBF)** | **86.1%** | 0.887 | 0.861 | 0.861 | 4.5% |
| **Naive Bayes** | 83.9% | 0.860 | 0.839 | 0.841 | 7.1% |
| **Logistic Regression** | 82.8% | 0.843 | 0.828 | 0.818 | 2.2% |

### Key Findings
- ✅ SVM achieved highest accuracy with excellent generalization
- ✅ All models showed minimal overfitting (< 10% gap)
- ✅ Transfer learning highly effective for bird classification
- ✅ PCA reduced dimensions by 94% with minimal accuracy loss
- ✅ Classical ML remains competitive with proper feature engineering

## 🛠️ Technologies Used

### Core Libraries
- **Python 3.8+**
- **PyTorch** - Deep learning framework for feature extraction
- **torchvision** - Pre-trained ResNet18 model
- **scikit-learn** - Classical ML algorithms and evaluation
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation
- **Matplotlib/Seaborn** - Visualization

### Models
- **ResNet18** (Pre-trained on ImageNet)
- **Gaussian Naive Bayes**
- **Support Vector Machine (RBF kernel)**
- **Logistic Regression**

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@article{baral2024bird,
  title={Bird Species Classification Using Machine Learning: A Comparative Study of Traditional Algorithms},
  author={Baral, Prashant},
  journal={School of Computer Science and Engineering, LPU},
  year={2024}
}
```

### Dataset Citation
```bibtex
@techreport{WahCUB_200_2011,
  Title = {The Caltech-UCSD Birds-200-2011 Dataset},
  Author = {Wah, C. and Branson, S. and Welinder, P. and Perona, P. and Belongie, S.},
  Year = {2011},
  Institution = {California Institute of Technology},
  Number = {CNS-TR-2011-001}
}
```

## 👤 Contact

**Prashant Baral**
- Email: baralprashant09@gmail.com
- GitHub: [@Prashant-Baral](https://github.com/Prashant-Baral)

## 🙏 Acknowledgments

- Caltech-UCSD for the CUB-200-2011 dataset
- PyTorch team for pre-trained ResNet18 model
- scikit-learn developers for classical ML implementations
- Lovely Professional University for research support

---

**⭐ If you find this project helpful, please consider giving it a star!**