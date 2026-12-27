# Heart Disease Risk Classification using a Multilayer Perceptron

CM4310 Artificial Neural Networks & Evolutionary Computing, Mini Project.

A Multilayer Perceptron (scikit-learn `MLPClassifier`) that classifies whether a patient has heart disease from 13 clinical measurements, using the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (id=45).

## How to run

Requires Python 3.12 and an internet connection for the first run.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python heart_disease_mlp.py
```

The script downloads the dataset and writes figures and result tables to `outputs/`.

## Data

- 303 patients, 13 features.
- Missing values: `ca` (4) and `thal` (2), imputed with the median and most frequent value.
- The original target has five classes (0-4). It is converted to binary: no disease (164) vs. disease (139).
- Outliers are clinically plausible, so they are retained and handled by standardisation.

![Class distribution](outputs/fig_class_distribution.png)

![Boxplots](outputs/fig_boxplots.png)

## Method

- Stratified 80/20 train/test split before any fitting; imputers, encoders and scalers sit inside a `Pipeline` to prevent data leakage.
- One-hot encoding for `cp`, `restecg`, `slope`, `thal`; 22 inputs after encoding.
- ReLU hidden layer, sigmoid output, cross-entropy loss, Adam, L2 `alpha=0.001`, seed 42.
- Training budget (100 epochs) and architecture (one layer of 32 neurons) chosen by 5-fold cross-validation on the training set.

## Results (61 test patients)

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0.918 | 0.871 | 0.964 | 0.915 | 0.957 |

Cross-validation accuracy was lower (0.843) and is the more cautious estimate.

![Confusion matrix](outputs/fig_confusion_matrix.png)

In screening, a false negative (a missed patient) is more harmful than a false positive (an extra test), so recall matters most. Lowering the threshold to 0.22 removed the one false negative but raised false positives from 4 to 12.

## Experiments

### Input standardisation (16 neurons, 100 epochs)

| Input | CV accuracy | CV F1 | Test accuracy |
|---|---|---|---|
| Standardised | 0.835 | 0.814 | 0.869 |
| Raw | 0.773 | 0.737 | 0.869 |

![Standardisation](outputs/fig_exp_scaling.png)

The result depends on training length: at 500 epochs the standardised model overfits and the raw model scores higher in cross-validation (0.793 vs. 0.768).

![Training budget](outputs/fig_epoch_budget.png)

### Hidden neurons and depth

| Hidden layers | CV train | CV validation | Test |
|---|---|---|---|
| 8 | 0.854 | 0.806 | 0.885 |
| 16 | 0.884 | 0.835 | 0.869 |
| 32 | 0.896 | 0.843 | 0.918 |
| 64 | 0.895 | 0.826 | 0.902 |
| 128 | 0.938 | 0.793 | 0.885 |
| 16-8 | 0.899 | 0.843 | 0.869 |
| 32-16 | 0.932 | 0.810 | 0.869 |
| 64-32 | 0.971 | 0.805 | 0.852 |

![Architectures](outputs/fig_exp_architecture.png)

Small networks underfit slightly; large ones overfit (training accuracy rises while validation falls). A second layer gave no clear gain.

![Learning curves](outputs/fig_learning_curves.png)

## Limitations

The dataset is small, comes from a single clinic in the 1980s, and only one seed and test split were used. This is a course exercise and not for clinical use.

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
