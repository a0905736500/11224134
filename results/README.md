# 實驗結果

2026/12/27 在 Google Colab（T4 GPU）實際執行 `COVID19胸部X光分類.ipynb` 的結果。

| 指標（測試集，門檻 0.5） | 值 |
|---|---|
| Accuracy | 0.9773 |
| Sensitivity（COVID-19） | 0.9737 |
| Specificity | 0.9813 |
| Precision（COVID-19） | 0.9831 |
| AUC | 0.9970 |
| TP / TN / FP / FN | 2332 / 2100 / 40 / 63 |

驗證集 Youden 門檻 0.4923：accuracy 0.9771、sensitivity 0.9737、specificity 0.9808、precision 0.9827、TP/TN/FP/FN = 2332/2099/41/63。

## 圖表

- `training_curves.png`：訓練／驗證 loss 與驗證 accuracy、AUC 曲線
- `confusion_matrix_roc.png`：測試集混淆矩陣（門檻 0.5）與 ROC 曲線
- `gradcam.png`：Grad-CAM 熱區圖（範例陽性影像，預測機率 0.9741）
