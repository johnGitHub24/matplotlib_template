# Matplotlib 視覺化結果常用的程式開發範本

## 📋 目錄

1. [概述](#概述)
2. [功能說明](#功能說明)
3. [使用時機與優缺點](#使用時機與優缺點)
4. [安裝需求](#安裝需求)
5. [快速開始](#快速開始)
6. [程式碼結構](#程式碼結構)
7. [視覺化類型說明](#視覺化類型說明)
8. [最佳實踐](#最佳實踐)

---

## 概述

本範本提供一個完整的 Python 程式範例，展示如何使用 Matplotlib 進行資料視覺化。包含：

- ✅ 產生簡單的測試資料（連續特徵與目標）
- ✅ 將資料寫入 CSV 並讀取
- ✅ 多種 Matplotlib 視覺化（散點圖、折線圖、分類邊界等）
- ✅ 完整的使用時機與優缺點說明

---

## 功能說明

### 1. 資料產生 (`generate_test_data`)

產生包含以下欄位的測試資料：
- **特徵1、特徵2**：連續特徵變數
- **目標**：分類目標（0 或 1）
- **連續目標**：迴歸目標變數
- **日期**：時間序列日期
- **時間序列值**：時間序列資料

### 2. CSV 讀寫

- `save_to_csv()`: 將 DataFrame 儲存為 CSV
- `load_from_csv()`: 從 CSV 讀取資料

### 3. 視覺化函數

| 函數 | 圖表類型 | 用途 |
|------|---------|------|
| `plot_scatter()` | 散點圖 | 探索兩個變數的關係 |
| `plot_line_chart()` | 折線圖 | 顯示時間序列趨勢 |
| `plot_classification_boundary()` | 分類邊界圖 | 視覺化分類模型決策區域 |
| `plot_regression_scatter()` | 迴歸散點圖 | 顯示連續變數關係與迴歸線 |
| `create_summary_plot()` | 綜合圖表 | 多子圖展示不同視覺化 |

---

## 使用時機與優缺點

### 📊 散點圖 (Scatter Plot)

**使用時機：**
- 探索兩個連續變數之間的關係
- 觀察資料的分佈模式
- 檢查是否有異常值
- 識別資料群組或聚類

**優點：**
- ✅ 直觀顯示變數關係
- ✅ 容易識別群組或模式
- ✅ 適合小到中等資料量（< 10,000 點）
- ✅ 可以同時顯示多個維度（顏色、大小）

**缺點：**
- ❌ 資料量大時會重疊，難以閱讀
- ❌ 難以看出確切的數值
- ❌ 不適合超過 3 個維度

---

### 📈 折線圖 (Line Chart)

**使用時機：**
- 顯示資料隨時間的變化趨勢
- 觀察週期性模式（季節性、週期性）
- 分析趨勢和異常值
- 比較多個時間序列

**優點：**
- ✅ 清楚顯示時間趨勢
- ✅ 容易識別異常值
- ✅ 適合連續時間資料
- ✅ 可以同時顯示多條線

**缺點：**
- ❌ 不適合離散資料
- ❌ 資料點過多時會擁擠
- ❌ 需要時間軸資料

---

### 🎯 分類邊界圖 (Classification Boundary)

**使用時機：**
- 視覺化分類模型的決策區域
- 理解模型如何區分不同類別
- 評估模型的分類效果
- 展示決策邊界的形狀

**優點：**
- ✅ 清楚顯示決策邊界
- ✅ 直觀理解模型行為
- ✅ 適合二維特徵空間
- ✅ 可以比較不同模型

**缺點：**
- ❌ 僅適用於二維特徵（需要降維）
- ❌ 計算成本較高（需要網格預測）
- ❌ 高維度資料需要降維處理

---

### 📉 迴歸散點圖 (Regression Scatter)

**使用時機：**
- 探索連續變數之間的線性關係
- 評估迴歸模型的適合度
- 識別離群值
- 檢查殘差分佈

**優點：**
- ✅ 顯示變數關係強度
- ✅ 容易添加迴歸線
- ✅ 適合探索性分析
- ✅ 可以顯示信賴區間

**缺點：**
- ❌ 僅顯示二維關係
- ❌ 需要額外分析確認因果
- ❌ 非線性關係可能被忽略

---

## 安裝需求

```bash
pip install numpy pandas matplotlib scikit-learn
```

或使用 requirements.txt：

```bash
pip install -r requirements.txt
```

---

## 快速開始

### 1. 執行範例程式

```bash
python main.py
```

### 2. 產生的檔案

執行後會產生以下檔案：

```
data/
  └── test_data.csv          # 測試資料

figures/
  ├── scatter_plot.png        # 散點圖
  ├── line_chart.png          # 折線圖
  ├── classification_boundary.png  # 分類邊界圖
  ├── regression_scatter.png  # 迴歸散點圖
  └── summary_plot.png        # 綜合圖表
```

### 3. 自訂使用

```python
from main import (
    generate_test_data,
    save_to_csv,
    load_from_csv,
    plot_scatter,
    plot_line_chart
)

# 產生資料
df = generate_test_data(n_samples=500)

# 儲存
save_to_csv(df, 'my_data.csv')

# 讀取
df = load_from_csv('my_data.csv')

# 視覺化
plot_scatter(df, 'my_scatter.png')
```

---

## 程式碼結構

```
main.py
├── generate_test_data()      # 產生測試資料
├── save_to_csv()            # 寫入 CSV
├── load_from_csv()          # 讀取 CSV
├── plot_scatter()           # 散點圖
├── plot_line_chart()        # 折線圖
├── plot_classification_boundary()  # 分類邊界
├── plot_regression_scatter() # 迴歸散點圖
├── create_summary_plot()    # 綜合圖表
└── main()                   # 主程式
```

---

## 視覺化類型說明

### 1. 散點圖範例

```python
plot_scatter(df, 'figures/scatter_plot.png')
```

**適用場景：**
- 探索性資料分析 (EDA)
- 檢查變數相關性
- 識別異常值

### 2. 折線圖範例

```python
plot_line_chart(df, 'figures/line_chart.png')
```

**適用場景：**
- 時間序列分析
- 趨勢分析
- 季節性檢測

### 3. 分類邊界圖範例

```python
plot_classification_boundary(df, 'figures/classification_boundary.png')
```

**適用場景：**
- 模型解釋性
- 決策邊界視覺化
- 模型比較

### 4. 迴歸散點圖範例

```python
plot_regression_scatter(df, 'figures/regression_scatter.png')
```

**適用場景：**
- 迴歸分析
- 線性關係檢查
- 殘差分析

---

## 最佳實踐

### 1. 圖表設計原則

- ✅ **清晰標題**：每個圖表都應有描述性標題
- ✅ **軸標籤**：清楚標示 X、Y 軸的意義
- ✅ **圖例**：多系列資料時使用圖例
- ✅ **網格線**：適度使用網格線提高可讀性
- ✅ **顏色選擇**：使用色盲友善的配色方案

### 2. 效能優化

- ✅ **資料取樣**：大資料集時先取樣再繪圖
- ✅ **解析度**：根據用途選擇適當的 DPI（報告用 300，網頁用 100）
- ✅ **關閉圖表**：使用 `plt.close()` 釋放記憶體

### 3. 中文字體設定

```python
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
```

### 4. 儲存設定

```python
plt.savefig('figure.png', dpi=300, bbox_inches='tight')
```

- `dpi=300`: 高解析度，適合列印
- `bbox_inches='tight'`: 自動調整邊距

---

## 延伸應用

### 1. 互動式視覺化

考慮使用 Plotly 或 Bokeh 進行互動式視覺化：

```python
import plotly.express as px
fig = px.scatter(df, x='特徵1', y='特徵2', color='目標')
fig.show()
```

### 2. 多子圖佈局

```python
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# 在各個 axes 上繪圖
```

### 3. 自訂樣式

```python
plt.style.use('seaborn-v0_8-darkgrid')
# 或使用自訂樣式
```

---

## 常見問題

### Q1: 中文顯示為方框？

**A:** 確保已設定中文字體：
```python
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
```

### Q2: 圖表儲存後空白？

**A:** 確保在 `plt.savefig()` 之前沒有呼叫 `plt.show()`

### Q3: 資料量大時繪圖很慢？

**A:** 考慮資料取樣或使用其他視覺化庫（如 Plotly）

---

## 參考資源

- [Matplotlib 官方文件](https://matplotlib.org/stable/contents.html)
- [Pandas 文件](https://pandas.pydata.org/docs/)
- [Scikit-learn 文件](https://scikit-learn.org/stable/)

---

**最後更新**: 2025-01-09






















