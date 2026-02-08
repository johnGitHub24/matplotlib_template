"""
Matplotlib 視覺化範例的單元測試
測試假資料產生與視覺化函數
"""

import unittest
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 添加父目錄到路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import (
    generate_test_data,
    save_to_csv,
    load_from_csv,
    plot_scatter,
    plot_line_chart,
    plot_classification_boundary,
    plot_regression_scatter,
    create_summary_plot
)


class TestDataGeneration(unittest.TestCase):
    """測試資料產生函數"""
    
    def setUp(self):
        """測試前準備"""
        self.n_samples = 100
        self.random_state = 42
        
    def test_generate_test_data_shape(self):
        """測試資料形狀"""
        df = generate_test_data(n_samples=self.n_samples, random_state=self.random_state)
        
        self.assertEqual(len(df), self.n_samples)
        self.assertIn('特徵1', df.columns)
        self.assertIn('特徵2', df.columns)
        self.assertIn('目標', df.columns)
        self.assertIn('連續目標', df.columns)
        self.assertIn('日期', df.columns)
        self.assertIn('時間序列值', df.columns)
    
    def test_generate_test_data_target_values(self):
        """測試目標變數值"""
        df = generate_test_data(n_samples=self.n_samples, random_state=self.random_state)
        
        # 目標應該是 0 或 1
        unique_values = df['目標'].unique()
        self.assertTrue(all(val in [0, 1] for val in unique_values))
    
    def test_generate_test_data_reproducibility(self):
        """測試資料可重現性（相同隨機種子應產生相同資料）"""
        df1 = generate_test_data(n_samples=self.n_samples, random_state=self.random_state)
        df2 = generate_test_data(n_samples=self.n_samples, random_state=self.random_state)
        
        pd.testing.assert_frame_equal(df1, df2)


class TestCSVOperations(unittest.TestCase):
    """測試 CSV 讀寫操作"""
    
    def setUp(self):
        """測試前準備"""
        self.test_data = generate_test_data(n_samples=50, random_state=42)
        self.test_filename = 'data/test_output.csv'
        
        # 確保目錄存在
        os.makedirs('data', exist_ok=True)
    
    def tearDown(self):
        """測試後清理"""
        if os.path.exists(self.test_filename):
            os.remove(self.test_filename)
    
    def test_save_to_csv_creates_file(self):
        """測試儲存 CSV 是否產生檔案"""
        save_to_csv(self.test_data, self.test_filename)
        self.assertTrue(os.path.exists(self.test_filename))
    
    def test_load_from_csv_returns_dataframe(self):
        """測試讀取 CSV 是否返回 DataFrame"""
        save_to_csv(self.test_data, self.test_filename)
        df_loaded = load_from_csv(self.test_filename)
        
        self.assertIsInstance(df_loaded, pd.DataFrame)
        self.assertEqual(len(df_loaded), len(self.test_data))


class TestVisualizationFunctions(unittest.TestCase):
    """測試視覺化函數"""
    
    def setUp(self):
        """測試前準備"""
        self.test_data = generate_test_data(n_samples=100, random_state=42)
        
        # 確保目錄存在
        os.makedirs('figures', exist_ok=True)
        
        # 測試檔案路徑
        self.test_files = {
            'scatter': 'figures/test_scatter.png',
            'line': 'figures/test_line.png',
            'boundary': 'figures/test_boundary.png',
            'regression': 'figures/test_regression.png',
            'summary': 'figures/test_summary.png'
        }
    
    def tearDown(self):
        """測試後清理"""
        for filepath in self.test_files.values():
            if os.path.exists(filepath):
                os.remove(filepath)
    
    def test_plot_scatter_creates_file(self):
        """測試散點圖是否產生檔案"""
        plot_scatter(self.test_data, self.test_files['scatter'])
        self.assertTrue(os.path.exists(self.test_files['scatter']))
    
    def test_plot_line_chart_creates_file(self):
        """測試折線圖是否產生檔案"""
        plot_line_chart(self.test_data, self.test_files['line'])
        self.assertTrue(os.path.exists(self.test_files['line']))


class TestFakeDataGeneration(unittest.TestCase):
    """測試假資料產生（用於測試）"""
    
    def test_fake_data_structure(self):
        """測試假資料結構"""
        # 產生假資料
        fake_data = pd.DataFrame({
            'id': range(1, 101),
            'feature_a': np.random.randn(100),
            'feature_b': np.random.randn(100),
            'target': np.random.choice([0, 1], 100),
            'continuous_target': np.random.randn(100) * 10 + 50
        })
        
        # 檢查結構
        self.assertEqual(len(fake_data), 100)
        self.assertIn('id', fake_data.columns)
        self.assertIn('feature_a', fake_data.columns)
        self.assertIn('feature_b', fake_data.columns)
        self.assertIn('target', fake_data.columns)
        self.assertIn('continuous_target', fake_data.columns)


if __name__ == '__main__':
    # 確保必要的目錄存在
    os.makedirs('data', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    # 執行測試
    unittest.main(verbosity=2)






















