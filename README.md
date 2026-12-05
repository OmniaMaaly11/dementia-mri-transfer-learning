# Dementia and Alzheimer's Disease Multi-Class Classification Using Transfer Learning

Graduation project, BSc Computer Science (Artificial Intelligence), University of Hertfordshire (delivered at GAF, Cairo), 2026.
Supervisor: Dr. Lamees Mahmoud Nasser.

This project compares three ImageNet-pretrained CNNs (**VGG19**, **ResNet50**, **EfficientNetB3**) for classifying dementia severity from brain MRI slices into four classes: Non-Demented (ND), Very Mild Demented (VMD), Mild Demented (MD) and Moderate Demented (MoD). All models use the same data split, preprocessing approach and two-phase fine-tuning strategy.

## Results

Evaluated on the dataset's held-out **test set (640 images)**.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| VGG19 | 96% | 97% | 97% | 97% |
| ResNet50 | 96% | 96% | 91% | 93% |
| EfficientNetB3 | 73% | 80% | 80% | 77% |

VGG19 gave the most balanced per-class results. ResNet50 matched its accuracy but with lower recall on the rare Moderate class. EfficientNetB3 was clearly weaker, mainly on the Very Mild class (recall 0.40), and its training curves had not flattened by the last epoch.

The VGG19 and ResNet50 notebooks include their saved outputs. The saved outputs of the EfficientNetB3 notebook were cleared, so the results of the original run are kept as images in [`results/`](results/). All of them are shown in the gallery below.

## Results gallery

Classification reports and confusion matrices are on the test set (640 images). Curves show training vs. validation.

### VGG19

Fine-tuning stopped early at epoch 23. Most errors are between neighboring stages (Mild, Very Mild, Non-Demented).

<table>
<tr>
<td align="center"><b>Classification report (test)</b><br><img src="results/vgg19_classification_report.png" width="400"></td>
<td align="center"><b>Confusion matrix (test)</b><br><img src="results/vgg19_confusion_matrix.png" width="400"></td>
</tr>
<tr>
<td align="center"><b>Accuracy curve</b><br><img src="results/vgg19_accuracy_curve.png" width="400"></td>
<td align="center"><b>Loss curve</b><br><img src="results/vgg19_loss_curve.png" width="400"></td>
</tr>
</table>

### ResNet50

Smooth convergence over the full 50 epochs, with a small train-validation gap at the end.

<table>
<tr>
<td align="center"><b>Classification report (test)</b><br><img src="results/resnet50_classification_report.png" width="400"></td>
<td align="center"><b>Confusion matrix (test)</b><br><img src="results/resnet50_confusion_matrix.png" width="400"></td>
</tr>
<tr>
<td align="center"><b>Accuracy curve</b><br><img src="results/resnet50_accuracy_curve.png" width="400"></td>
<td align="center"><b>Loss curve</b><br><img src="results/resnet50_loss_curve.png" width="400"></td>
</tr>
</table>

### EfficientNetB3

Slower convergence and higher final loss; many Very Mild samples were classified as Non-Demented.

<table>
<tr>
<td align="center"><b>Classification report (test)</b><br><img src="results/efficientnetb3_classification_report.png" width="400"></td>
<td align="center"><b>Confusion matrix (test)</b><br><img src="results/efficientnetb3_confusion_matrix.png" width="400"></td>
</tr>
<tr>
<td align="center"><b>Accuracy curve</b><br><img src="results/efficientnetb3_accuracy_curve.png" width="400"></td>
<td align="center"><b>Loss curve</b><br><img src="results/efficientnetb3_loss_curve.png" width="400"></td>
</tr>
</table>

## Dataset

[OASIS Alzheimer's classification dataset (Kaggle)](https://www.kaggle.com/datasets/kanaadlimaye/alzheimers-classificationdataset): 2D axial MRI slices, four classes, with a pre-defined train / validation / test split that was kept unchanged.

The dataset is **not included** in this repository. Download it from the link above.

| Class | Train | Validation | Test |
|---|---|---|---|
| Non-Demented | 4444 | 649 | 319 |
| Very Mild Demented | 3130 | 443 | 230 |
| Mild Demented | 1298 | 173 | 86 |
| Moderate Demented | 88 | 15 | 5 |

## Method

- **Preprocessing:** each model's own Keras `preprocess_input`. Images are 224x224 (VGG19, ResNet50) and 300x300 (EfficientNetB3).
- **Class imbalance:** the training set is rebalanced by random oversampling with replacement (Mild to 2,000 and Moderate to 400 images; 9,974 training images in total). Random augmentation is applied on the fly to training images only (rotation up to 15 degrees, shifts up to 0.03, zoom up to 0.1, brightness 0.9 to 1.1). Balanced class weights are computed on the oversampled training set.
- **Model head:** Global Average Pooling, Dense(256, ReLU), Batch Normalization, Dropout (0.3 for VGG19 and ResNet50, 0.5 for EfficientNetB3), Softmax(4).
- **Phase 1:** base frozen, head trained with Adam (1e-4) for up to 10 epochs.
- **Phase 2:** top layers unfrozen (last 50 layers of the full model for VGG19 and EfficientNetB3, which includes the head; last 60 layers of the base for ResNet50), Adam (1e-5), up to 50 epochs.
- **Callbacks:** early stopping on validation loss (patience 5, best weights restored), learning-rate reduction on plateau (factor 0.2, patience 3), checkpoint on best validation accuracy.
- **Other settings:** batch size 32 (64 for ResNet50); mixed-precision (float16) on a Colab T4 GPU. ResNet50's phase 1 ran without class weights (phase 2 uses them).
- **Evaluation:** accuracy, precision, recall, F1, confusion matrices and training curves; the validation set was used for model selection and the test set for the final report. The VGG19 notebook also draws per-class ROC curves.

## Repository structure

```
.
├── notebooks/
│   ├── vgg19.ipynb
│   ├── resnet50.ipynb
│   └── efficientnetb3.ipynb
├── results/                      (reports, confusion matrices and curves for each model)
├── requirements.txt
└── README.md
```

## How to run

1. Download the dataset from Kaggle and upload it to your Google Drive.
2. Open a notebook in Google Colab and choose a GPU runtime.
3. In the `!cp` cell near the top, set the Drive path of the dataset if it differs.
4. Run all cells. Training each model takes a few hours on a T4 GPU.

Dependencies are listed in `requirements.txt` (Colab already includes most of them).

## Limitations

- Only 5 Moderate Demented images in the test set, so scores for that class are not reliable.
- The models work on 2D slices. The dataset provides no patient IDs, so a patient-level split cannot be verified.
- One dataset, with no external validation.
- Results come from a single training run per model, with no repeated runs.

## Future work

Cross-dataset validation (for example ADNI), Grad-CAM explainability, 3D MRI models, ensembles.

## Contact

Omnia Mohamed Abdelaziz Maaly, omniamaalyyy@gmail.com
