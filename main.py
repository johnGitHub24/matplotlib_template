"""
Matplotlib 視覺化範例程式
包含資料產生、CSV 讀寫、多種圖表視覺化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import os

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 建立輸出目錄
os.makedirs('data', exist_ok=True)
os.makedirs('figures', exist_ok=True)


def generate_test_data(n_samples=300, random_state=42):
    """
    產生簡單的測試資料（連續特徵與目標）
    
    參數:
        n_samples: 樣本數量
        random_state: 隨機種子
    
    返回:
        DataFrame: 包含特徵和目標的資料
    """
    # 產生分類資料
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=random_state
    )
    
    # 轉換為 DataFrame
    df = pd.DataFrame(X, columns=['特徵1', '特徵2'])
    df['目標'] = y
    
    # 產生連續目標變數（用於迴歸）
    df['連續目標'] = 2 * df['特徵1'] + 1.5 * df['特徵2'] + np.random.normal(0, 0.5, n_samples)
    
    # 產生時間序列資料
    dates = pd.date_range('2024-01-01', periods=n_samples, freq='D')
    df['日期'] = dates
    df['時間序列值'] = np.sin(np.arange(n_samples) * 2 * np.pi / 30) + np.random.normal(0, 0.2, n_samples)
    
    return df


def save_to_csv(df, filename='data/test_data.csv'):
    """
    將資料寫入 CSV 檔案
    
    參數:
        df: DataFrame
        filename: 檔案名稱
    """
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✓ 資料已儲存至 {filename}")
    print(f"  資料形狀: {df.shape}")
    print(f"  前 5 筆資料:\n{df.head()}\n")


def load_from_csv(filename='data/test_data.csv'):
    """
    從 CSV 檔案讀取資料
    
    參數:
        filename: 檔案名稱
    
    返回:
        DataFrame
    """
    df = pd.read_csv(filename, encoding='utf-8-sig')
    # 轉換日期欄位
    if '日期' in df.columns:
        df['日期'] = pd.to_datetime(df['日期'])
    print(f"✓ 資料已從 {filename} 讀取")
    print(f"  資料形狀: {df.shape}\n")
    return df


def plot_scatter(df, save_path='figures/scatter_plot.png'):
    """
    散點圖：顯示兩個特徵與目標的關係
    
    使用時機:
        - 探索兩個連續變數之間的關係
        - 觀察資料的分佈模式
        - 檢查是否有異常值
    
    優點:
        - 直觀顯示變數關係
        - 容易識別群組或模式
        - 適合小到中等資料量
    
    缺點:
        - 資料量大時會重疊
        - 難以看出確切的數值
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 根據目標類別繪製不同顏色
    scatter = ax.scatter(
        df['特徵1'], 
        df['特徵2'], 
        c=df['目標'], 
        cmap='viridis',
        alpha=0.6,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    
    ax.set_xlabel('特徵1', fontsize=12)
    ax.set_ylabel('特徵2', fontsize=12)
    ax.set_title('散點圖：特徵1 vs 特徵2（依目標分類）', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='目標類別')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 散點圖已儲存至 {save_path}")
    plt.close()


def plot_line_chart(df, save_path='figures/line_chart.png'):
    """
    折線圖：顯示時間序列資料
    
    使用時機:
        - 顯示資料隨時間的變化趨勢
        - 觀察週期性模式
        - 分析趨勢和季節性
    
    優點:
        - 清楚顯示時間趨勢
        - 容易識別異常值
        - 適合連續時間資料
    
    缺點:
        - 不適合離散資料
        - 資料點過多時會擁擠
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(df['日期'], df['時間序列值'], 
            linewidth=2, 
            marker='o', 
            markersize=3,
            label='時間序列值',
            color='#667eea')
    
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('數值', fontsize=12)
    ax.set_title('折線圖：時間序列資料', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 旋轉日期標籤
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 折線圖已儲存至 {save_path}")
    plt.close()


def plot_classification_boundary(df, save_path='figures/classification_boundary.png'):
    """
    分類邊界圖：顯示分類模型的決策邊界
    
    使用時機:
        - 視覺化分類模型的決策區域
        - 理解模型如何區分不同類別
        - 評估模型的分類效果
    
    優點:
        - 清楚顯示決策邊界
        - 直觀理解模型行為
        - 適合二維特徵空間
    
    缺點:
        - 僅適用於二維特徵
        - 計算成本較高
        - 高維度需要降維
    """
    # 訓練簡單的分類模型
    X = df[['特徵1', '特徵2']].values
    y = df['目標'].values
    
    model = LogisticRegression()
    model.fit(X, y)
    
    # 建立網格
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # 預測網格點
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 繪圖
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 繪製決策邊界
    ax.contourf(xx, yy, Z, alpha=0.4, cmap=ListedColormap(['#ff9999', '#66b3ff']))
    
    # 繪製資料點
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, 
                        cmap=ListedColormap(['#ff0000', '#0000ff']),
                        edgecolors='black', 
                        linewidth=1,
                        s=50)
    
    ax.set_xlabel('特徵1', fontsize=12)
    ax.set_ylabel('特徵2', fontsize=12)
    ax.set_title('分類邊界圖：邏輯迴歸決策邊界', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 分類邊界圖已儲存至 {save_path}")
    plt.close()


def plot_regression_scatter(df, save_path='figures/regression_scatter.png'):
    """
    迴歸散點圖：顯示連續目標與特徵的關係
    
    使用時機:
        - 探索連續變數之間的線性關係
        - 評估迴歸模型的適合度
        - 識別離群值
    
    優點:
        - 顯示變數關係強度
        - 容易添加迴歸線
        - 適合探索性分析
    
    缺點:
        - 僅顯示二維關係
        - 需要額外分析確認因果
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 散點圖
    ax.scatter(df['特徵1'], df['連續目標'], 
              alpha=0.6, 
              s=50,
              color='#667eea',
              edgecolors='black',
              linewidth=0.5)
    
    # 添加迴歸線
    z = np.polyfit(df['特徵1'], df['連續目標'], 1)
    p = np.poly1d(z)
    ax.plot(df['特徵1'], p(df['特徵1']), 
           "r--", 
           linewidth=2, 
           label=f'迴歸線: y={z[0]:.2f}x+{z[1]:.2f}')
    
    ax.set_xlabel('特徵1', fontsize=12)
    ax.set_ylabel('連續目標', fontsize=12)
    ax.set_title('迴歸散點圖：特徵1 vs 連續目標', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 迴歸散點圖已儲存至 {save_path}")
    plt.close()


def create_summary_plot(df, save_path='figures/summary_plot.png'):
    """
    綜合圖表：多子圖展示不同視覺化
    
    使用時機:
        - 一次展示多種視覺化
        - 比較不同圖表類型
        - 製作報告或簡報
    
    優點:
        - 節省空間
        - 便於比較
        - 專業呈現
    
    缺點:
        - 可能過於擁擠
        - 需要仔細設計佈局
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 子圖1：散點圖
    axes[0, 0].scatter(df['特徵1'], df['特徵2'], c=df['目標'], cmap='viridis', alpha=0.6)
    axes[0, 0].set_title('散點圖', fontweight='bold')
    axes[0, 0].set_xlabel('特徵1')
    axes[0, 0].set_ylabel('特徵2')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 子圖2：折線圖（取前50個點）
    sample_df = df.head(50)
    axes[0, 1].plot(sample_df['日期'], sample_df['時間序列值'], marker='o', markersize=3)
    axes[0, 1].set_title('時間序列（前50點）', fontweight='bold')
    axes[0, 1].set_xlabel('日期')
    axes[0, 1].set_ylabel('數值')
    axes[0, 1].grid(True, alpha=0.3)
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45)
    
    # 子圖3：迴歸散點圖
    axes[1, 0].scatter(df['特徵1'], df['連續目標'], alpha=0.6, color='#667eea')
    z = np.polyfit(df['特徵1'], df['連續目標'], 1)
    p = np.poly1d(z)
    axes[1, 0].plot(df['特徵1'], p(df['特徵1']), "r--", linewidth=2)
    axes[1, 0].set_title('迴歸散點圖', fontweight='bold')
    axes[1, 0].set_xlabel('特徵1')
    axes[1, 0].set_ylabel('連續目標')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 子圖4：目標分佈直方圖
    axes[1, 1].hist(df['目標'], bins=2, alpha=0.7, color=['#ff9999', '#66b3ff'], edgecolor='black')
    axes[1, 1].set_title('目標變數分佈', fontweight='bold')
    axes[1, 1].set_xlabel('目標類別')
    axes[1, 1].set_ylabel('頻率')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('資料視覺化綜合圖表', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 綜合圖表已儲存至 {save_path}")
    plt.close()


def main():
    """主程式"""
    print("=" * 60)
    print("Matplotlib 視覺化範例程式")
    print("=" * 60)
    print()
    
    # 1. 產生測試資料
    print("【步驟 1】產生測試資料...")
    df = generate_test_data(n_samples=300, random_state=42)
    print()
    
    # 2. 寫入 CSV
    print("【步驟 2】將資料寫入 CSV...")
    save_to_csv(df, 'data/test_data.csv')
    print()
    
    # 3. 讀取 CSV
    print("【步驟 3】從 CSV 讀取資料...")
    df_loaded = load_from_csv('data/test_data.csv')
    print()
    
    # 4. 視覺化
    print("【步驟 4】開始視覺化...")
    print()
    
    plot_scatter(df_loaded, 'figures/scatter_plot.png')
    plot_line_chart(df_loaded, 'figures/line_chart.png')
    plot_classification_boundary(df_loaded, 'figures/classification_boundary.png')
    plot_regression_scatter(df_loaded, 'figures/regression_scatter.png')
    create_summary_plot(df_loaded, 'figures/summary_plot.png')
    
    print()
    print("=" * 60)
    print("✓ 所有視覺化完成！")
    print("=" * 60)
    print("\n產生的檔案：")
    print("  - data/test_data.csv")
    print("  - figures/scatter_plot.png")
    print("  - figures/line_chart.png")
    print("  - figures/classification_boundary.png")
    print("  - figures/regression_scatter.png")
    print("  - figures/summary_plot.png")


if __name__ == '__main__':
    main()






















