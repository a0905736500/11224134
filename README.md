# 基於深度學習的醫學影像分類 — COVID-19 胸部 X 光診斷輔助

**姓名：朱原均｜學號：11224134**

**姓名：賴至璟｜學號：11224116**（班級待補）

## 一、專案簡介

本專案使用深度學習遷移學習，對胸部 X 光影像進行二元分類（Normal 正常 / COVID-19 陽性），
作為醫學影像輔助篩檢的教學研究。

實作題目由老師指定，參考 CSDN 部落客 woshicver 的文章〈COVID-19：使用深度学习的医学诊断〉（2021）。
該文為舊作法（TensorFlow/Keras + ResNet50 + CoronaHack 資料集），本專案依照老師指示，
以 AI 工具協助、Google Colab 新模組流程完成：改用 PyTorch + timm 載入現代預訓練模型 ConvNeXt-Tiny，
資料改用數量較大且切分完整的 COVID-QU-Ex 子集，並以嚴謹的 Train/Val/Test 切分與醫學評估指標驗證。

| 項目 | 內容 |
|---|---|
| 任務 | 胸部 X 光二元分類（Normal / COVID-19） |
| 方法 | 遷移學習：ConvNeXt-Tiny（ImageNet-12k 預訓練，兩階段微調） |
| 使用工具 | Google Colab、PyTorch、timm、Hugging Face datasets、scikit-learn、matplotlib、seaborn |
| AI 協作工具 | Muse（查證、程式撰寫、報告草稿；學生負責指令、檢查與決策） |
| 程式碼 | `COVID19胸部X光分類.ipynb` |

> ⚠️ 本專案為課程學習用途。模型輸出僅供研究與輔助篩檢討論，**不能取代醫師診斷或 PCR 等臨床檢驗**。

## 二、資料集

使用 COVID-QU-Ex（Qatar University）的 COVID-19 vs Normal 子集，保留原始 Train/Val/Test 切分，
標籤 `normal=0`、`covid19=1`，影像大小 256×256，notebook 執行時會自動下載，不需手動放資料。

| Split | COVID-19 | Normal | 合計 |
|---|---:|---:|---:|
| Train | 7,658 | 6,849 | 14,507 |
| Val | 1,903 | 1,712 | 3,615 |
| Test | 2,395 | 2,140 | 4,535 |

不使用參考文章的 CoronaHack 資料集，原因是其中 COVID-19 陽性影像僅數十張，
且混合不同來源與年齡層影像，模型容易學到與疾病無關的捷徑特徵，成績容易高估。

- Kaggle 原始資料集：https://www.kaggle.com/datasets/anasmohammedtahir/covidqu
- Hugging Face 鏡像子集：https://huggingface.co/datasets/dacntt-kltn/covid-normal-cxr

## 三、方法與流程

### 1. 資料前處理

- **訓練集增強**：隨機裁切（224×224）、水平翻轉、小角度旋轉（±7°）、亮度/對比調整；增強只用於訓練集，避免驗證與測試被污染。
- **驗證/測試集**：固定 Resize 256 後中心裁切 224，確保每次評估條件一致。
- **正規化**：使用 ImageNet 平均值與標準差，配合預訓練權重的輸入分布。

### 2. 模型架構

ConvNeXt 是 2022 年提出的現代卷積網路，把 Vision Transformer 的設計元素
（大卷積核、LayerNorm、GELU、倒瓶頸結構）帶回 CNN 架構，
ImageNet 表現明顯優於參考文章的 ResNet50（top-1 約 82–83% 對約 76%）。
醫學影像資料量不大，CNN 在小資料微調時通常比純 Transformer 穩定。

| 項目 | 內容 |
|---|---|
| 模型 | ConvNeXt-Tiny（timm: `convnext_tiny.in12k_ft_in1k`） |
| 預訓練 | ImageNet-12k 預訓練、ImageNet-1k 微調 |
| 參數量 | 約 2,860 萬 |
| 輸入 | 224×224×3 |
| 輸出 | 2 類（Normal / COVID-19） |

### 3. 訓練設定

兩階段遷移學習：先凍結骨幹只訓練分類頭，讓分類頭對齊任務；
再解凍全模型以較小學習率微調，適應 X 光影像的領域差異。

| 設定 | 值 |
|---|---|
| 第一階段 | 凍結骨幹，訓練分類頭，2 epochs，學習率 1e-3 |
| 第二階段 | 全模型微調，最多 8 epochs，學習率 2e-4，cosine 衰減 |
| 損失函數 | CrossEntropy（類別權重 + label smoothing 0.05） |
| 最佳化器 | AdamW（weight decay 0.05） |
| Batch size | 32 |
| 混合精度 | AMP（加速並節省 GPU 記憶體） |
| Early Stopping | 驗證 AUC 連續 3 個 epoch 未改善即停止 |
| 模型保存 | 驗證 AUC 最高的模型存為 `best_model.pth`（權重檔不進 GitHub） |
| 隨機種子 | 42（固定以利重現） |

### 4. 評估與可解釋性

- 測試集只在最後評估一次，不像參考文章把測試集同時當驗證集，避免成績高估。
- 除 accuracy 外，報告醫學篩檢更重要的 sensitivity（敏感度）、specificity（特異度）、AUC 與 ROC 曲線。
- 門檻同時報告固定 0.5 與驗證集 Youden 指數選出的門檻，比較漏診與誤報的取捨。
- 以 Grad-CAM 熱區圖檢視模型關注區域是否落在肺部，而非影像邊緣或文字標記。

## 四、實驗結果

以下為 2026/12/27 在 Google Colab（T4 GPU）實際執行 notebook 的結果，
測試集共 4,535 張（COVID-19 2,395 張、Normal 2,140 張），測試集僅在最後評估一次。

| 指標（測試集） | 門檻 0.5 | 驗證集 Youden 門檻（0.4923） |
|---|---|---|
| Accuracy | 0.9773 | 0.9771 |
| Sensitivity（COVID-19） | 0.9737 | 0.9737 |
| Specificity | 0.9813 | 0.9808 |
| Precision（COVID-19） | 0.9831 | 0.9827 |
| AUC | 0.9970 | 0.9970 |
| TP / TN / FP / FN | 2332 / 2100 / 40 / 63 | 2332 / 2099 / 41 / 63 |

![訓練曲線](results/training_curves.png)

![混淆矩陣與 ROC 曲線](results/confusion_matrix_roc.png)

![Grad-CAM 熱區圖](results/gradcam.png)

### 結果分析

- **整體區分能力**：測試集 AUC 達 0.9970，accuracy 0.9773，顯示 ConvNeXt-Tiny 遷移學習在此資料集上能有效區分 COVID-19 與正常胸部 X 光。訓練曲線顯示驗證 AUC 從第一個 epoch 起即在 0.96 以上，後期穩定接近 0.99 以上，驗證 accuracy 約 0.97，未見明顯過擬合（train/val loss 後期同步下降至約 0.16）。
- **漏診與誤報的取捨**：門檻 0.5 時 sensitivity 為 0.9737（2,395 張陽性漏掉 63 張），specificity 為 0.9813（2,140 張正常誤報 40 張）。篩檢場景通常更怕漏診，若要再提高 sensitivity，可降低門檻，但會增加誤報，需依使用情境取捨。
- **門檻選擇**：驗證集 Youden 指數選出的門檻為 0.4923，與固定門檻 0.5 非常接近，測試結果幾乎相同（僅多 1 張誤報），表示模型機率校準良好，固定門檻 0.5 已足夠。
- **Grad-CAM 檢查（重要限制）**：範例陽性影像（預測機率 0.9741）的熱區除了下肺野一帶有反應外，**最強的熱區落在影像上方兩側肩部／邊緣區域**，而非典型肺部病灶位置。這提示模型可能部分依賴與疾病無關的捷徑特徵（例如不同來源影像的邊緣、標記或拍攝差異）。因此即使指標很高，也不能直接推論模型學到的是真正的病理特徵，臨床泛化能力需以外部資料集再驗證；後續可考慮肺野裁切（lung cropping）或遮罩前處理，迫使模型專注於肺部區域。
- **與參考文章比較**：兩者資料集與切分方式不同，不能直接比較準確率；本專案的改進在於資料量與切分嚴謹度（測試集不參與選模）、現代預訓練模型，以及 sensitivity／specificity／AUC／門檻選擇與 Grad-CAM 等完整評估。

詳細圖表見 `results/` 資料夾，原始指標見 notebook 最後儲存格輸出。

## 五、與參考文章的差異

| 項目 | 參考文章（2021 舊作法） | 本專案 |
|---|---|---|
| 執行環境 | Kaggle 路徑寫死 | Google Colab，上傳 notebook 即可執行 |
| 框架 | TensorFlow/Keras | PyTorch + timm |
| 模型 | ResNet50（2015） | ConvNeXt-Tiny（2022，ImageNet-12k 預訓練） |
| 資料集 | CoronaHack（陽性僅數十張，來源混雜） | COVID-QU-Ex 子集（train 14,507 張，兩類較均衡） |
| 資料切分 | 測試集兼作驗證集（評估洩漏） | Train/Val/Test 三分，測試集最後才評估 |
| 訓練方式 | 凍結骨幹單階段 | 兩階段微調 + AMP + early stopping |
| 評估指標 | 分類報告、混淆矩陣 | 另加 sensitivity、specificity、AUC、ROC、門檻選擇 |
| 可解釋性 | 無 | Grad-CAM 熱區圖 |
| 程式可重現性 | 未標版本、變數名稱前後不一致 | 固定隨機種子、notebook 一鍵全部執行 |
| AI 協作 | 無 | 全程記錄 AI 工具分工與人工檢查點（見下節） |

## 六、AI 協作過程

本專案依老師指示以 AI 工具（Muse）協助完成，分工與人工檢查點如下：

| 步驟 | 學生指令／決策 | AI 工具產出 | 人工檢查 |
|---|---|---|---|
| 理解題目 | 提供老師指定的參考文章連結 | 讀完整篇文章，整理方法與問題 | 確認摘要與原文一致 |
| 確認規範 | 轉達老師說明（AI 工具、Colab 新模組、1/5 前、最後上 GitHub） | 提出新模組方案 | 確認期限與作法方向 |
| 模型選型 | 要求不用過時作法 | 查證 ConvNeXt / EfficientNetV2，建議 ConvNeXt-Tiny | 確認 Colab 免費 GPU 可執行 |
| 資料集 | — | 指出 CoronaHack 陽性過少，改用 COVID-QU-Ex 並查證數量 | 確認標籤定義與切分 |
| 程式撰寫 | 要求可直接在 Colab 執行 | 產生 notebook（安裝、載入、訓練、評估、Grad-CAM） | 上傳 Colab 實際執行（2026/12/27 完成，T4 GPU） |
| 報告與上傳 | 參考別組 GitHub 範例格式 | 整理 README 報告與 repo 結構 | 填入實測數字、補學號、推送 GitHub |

心得：AI 工具最有價值的是快速查證與產生可執行程式，但關鍵決策（模型、資料集、切分）
都要附來源再人工確認；實際訓練結果不能由 AI 代填，必須自己在 Colab 跑出來。

## 七、執行方式

### 環境

- Google Colab（GPU 執行階段，免費版即可）
- 主要套件：`torch`、`timm`、`datasets`、`scikit-learn`、`matplotlib`、`seaborn`
  （Colab 已內建 PyTorch，notebook 第一格會自動安裝 `timm` 與 `datasets`）

### 步驟

1. 開啟 [Google Colab](https://colab.research.google.com)，上傳 `COVID19胸部X光分類.ipynb`。
2. 「執行階段 → 變更執行階段類型 → 硬體加速器選 GPU」。
3. 「執行階段 → 全部執行」：安裝套件 → 下載資料集 → 前處理 → 兩階段訓練 → 測試評估 → Grad-CAM。
4. 最後儲存格會印出測試集指標表，並下載 `metrics.json`、圖表等結果檔。
5. 把指標填入本 README「四、實驗結果」，圖表放進 `results/`，commit 回 GitHub。

## 八、專案結構

```text
.
├── COVID19胸部X光分類.ipynb   # 主程式（Google Colab 執行）
├── results/                    # Colab 實測結果與圖表
├── requirements.txt
├── .gitignore                  # 模型權重與資料集不進 GitHub
└── README.md                   # 本報告
```

## 九、限制與反思

- **資料限制**：公開資料集來自特定機構與疫情時期，跨院所泛化能力未經驗證。
- **切分限制**：資料集未提供可核對的病人層級切分資訊，成績解讀須保守。
- **臨床限制**：COVID-19 的 X 光表現與其他肺炎可能重疊，本模型僅供教學研究，不能取代 PCR 與醫師判讀。
- **公平性**：資料集族群分布未完整揭露，實際應用前需做分組評估。
- **後續改進**：加入病毒性肺炎等多類別、外部資料集驗證、機率校準、模型集成。

## 十、參考資料

- woshicver，〈COVID-19：使用深度学习的医学诊断〉，CSDN，2021。https://blog.csdn.net/woshicver/article/details/120398109
- Liu, Z. et al. “A ConvNet for the 2020s.” CVPR 2022. https://arxiv.org/abs/2201.03545
- Tahir, A. M. et al. “COVID-19 Infection Localization and Severity Grading from Chest X-ray Images.” *Computers in Biology and Medicine* 139, 105002 (2021). https://doi.org/10.1016/j.compbiomed.2021.105002
- Chowdhury, M. E. H. et al. “Can AI Help in Screening Viral and COVID-19 Pneumonia?” *IEEE Access* 8, 132665–132676 (2020). https://doi.org/10.1109/ACCESS.2020.3010287
- COVID-QU-Ex 資料集：https://www.kaggle.com/datasets/anasmohammedtahir/covidqu
- timm（PyTorch Image Models）：https://github.com/huggingface/pytorch-image-models
- Google Colab：https://colab.research.google.com
