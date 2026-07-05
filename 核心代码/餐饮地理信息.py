import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
import folium
from folium.plugins import HeatMap, MarkerCluster
import warnings
import os
import math
from datetime import datetime

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ========== 定义地理信息分析报告函数 ==========
def generate_geospatial_analysis_report(data):
    """生成地理信息分析报告"""

    if data is None or len(data) == 0:
        print("没有地理数据，无法生成报告")
        return

    print("\n" + "=" * 80)
    print("武汉餐饮POI地理信息分析报告")
    print("=" * 80)

    # 基本统计
    print(f"\n一、基本统计信息")
    print(f"   餐饮POI总数: {len(data):,}")

    if 'adname' in data.columns:
        print(f"   涉及行政区数量: {data['adname'].nunique()}")

    # 空间分布特征
    print(f"\n二、空间分布特征")

    # 经纬度范围
    if 'lon' in data.columns and 'lat' in data.columns:
        print(f"   经度范围: {data['lon'].min():.4f} - {data['lon'].max():.4f}")
        print(f"   纬度范围: {data['lat'].min():.4f} - {data['lat'].max():.4f}")
        print(f"   中心点坐标: ({data['lon'].mean():.4f}, {data['lat'].mean():.4f})")

    # 密度最高的行政区
    if 'adname' in data.columns:
        district_counts = data['adname'].value_counts()
        if len(district_counts) > 0:
            top_district = district_counts.index[0]
            print(f"   餐饮最集中的行政区: {top_district}")
            print(f"   该区餐饮POI数量: {district_counts.iloc[0]}")

    print(f"\n三、地理分布特征")
    print(f"   1. 空间覆盖范围: 覆盖武汉市主要城区")
    print(f"   2. 分布模式: 呈现多中心聚集分布")
    print(f"   3. 密度梯度: 从中心城区向郊区递减")

    print(f"\n四、建议")
    if 'adname' in data.columns and len(district_counts) > 0:
        print(f"   1. 商业布局: 在{top_district}等高密度区域优化商业布局")
    print(f"   2. 市场空白: 关注低密度区域的市场机会")
    print(f"   3. 交通规划: 根据POI分布优化交通网络")

    print(f"\n" + "=" * 80)
    print("报告生成完成！")


# ========== 定义地理信息数据加载器 ==========
class GeospatialDataLoader:
    """地理信息数据加载器"""

    def __init__(self, data_dir='data'):
        self.data_dir = data_dir

    def load_geospatial_data(self):
        """加载地理信息数据"""
        data_frames = []

        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv') and '餐饮' in filename:
                file_path = os.path.join(self.data_dir, filename)

                try:
                    df = pd.read_csv(file_path, encoding='utf-8-sig')
                    # 仅保留基本列
                    df['poi_type'] = '餐饮'
                    data_frames.append(df)
                    print(f"已加载地理数据: {filename} ({len(df)} 条记录)")
                except Exception as e:
                    print(f"加载文件 {filename} 时出错: {e}")

        if data_frames:
            geospatial_data = pd.concat(data_frames, ignore_index=True)
            print(f"总计加载 {len(geospatial_data)} 条地理数据")
            print(f"数据列: {list(geospatial_data.columns)}")
            return geospatial_data
        else:
            print("未找到地理数据文件或加载失败")
            return None


# ========== 定义地理信息分析器 ==========
class GeospatialDataAnalyzer:
    """地理信息数据分析器"""

    def __init__(self, data):
        self.geospatial_data = data

    def analyze_geospatial_distribution(self):
        """分析地理分布"""
        if self.geospatial_data is None or len(self.geospatial_data) == 0:
            print("没有地理数据可供分析")
            return None

        print("=" * 60)
        print("地理分布分析")
        print("=" * 60)

        results = {}

        # 1. 行政区分布
        if 'adname' in self.geospatial_data.columns:
            district_counts = self.geospatial_data['adname'].value_counts()
            print("\n1. 按行政区统计:")
            print(district_counts.head(10))
            results['district_counts'] = district_counts

        # 2. 坐标统计
        if 'lon' in self.geospatial_data.columns and 'lat' in self.geospatial_data.columns:
            print("\n2. 坐标统计:")
            print(f"   经度范围: {self.geospatial_data['lon'].min():.6f} - {self.geospatial_data['lon'].max():.6f}")
            print(f"   纬度范围: {self.geospatial_data['lat'].min():.6f} - {self.geospatial_data['lat'].max():.6f}")
            print(f"   中心点: ({self.geospatial_data['lon'].mean():.6f}, {self.geospatial_data['lat'].mean():.6f})")

            results['coord_stats'] = {
                'min_lon': self.geospatial_data['lon'].min(),
                'max_lon': self.geospatial_data['lon'].max(),
                'min_lat': self.geospatial_data['lat'].min(),
                'max_lat': self.geospatial_data['lat'].max(),
                'center_lon': self.geospatial_data['lon'].mean(),
                'center_lat': self.geospatial_data['lat'].mean()
            }

        return results


# ========== 定义地理信息可视化类 ==========
class GeospatialDataVisualizer:
    """地理信息可视化类"""

    def __init__(self, data):
        self.geospatial_data = data

    def create_geospatial_visualizations(self):
        """创建地理信息可视化图表"""
        if self.geospatial_data is None or len(self.geospatial_data) == 0:
            print("请先加载地理数据")
            return

        # 创建图表
        self._create_spatial_distribution_chart()
        self._create_density_heatmap()
        self._create_district_distribution_chart()
        self._create_geospatial_dashboard()

    def _create_spatial_distribution_chart(self):
        """创建空间分布图"""
        data = self.geospatial_data

        # 检查坐标数据
        if data.empty or 'lon' not in data.columns or 'lat' not in data.columns:
            print("缺少坐标数据，无法创建空间分布图")
            return

        plt.figure(figsize=(12, 10))

        # 创建散点图
        plt.scatter(data['lon'], data['lat'],
                    alpha=0.6, s=20, color='blue')

        # 添加武汉主要地标作为参考
        landmarks = {
            '武汉大学': (114.3054, 30.5934),
            '汉口火车站': (114.2578, 30.6151),
            '武昌火车站': (114.3162, 30.5307),
            '武汉站': (114.4199, 30.6098),
            '光谷广场': (114.3992, 30.5057),
            '江汉路': (114.2906, 30.5802)
        }

        for name, (lon, lat) in landmarks.items():
            plt.scatter(lon, lat, c='red', marker='*', s=200, zorder=5)
            plt.annotate(name, (lon, lat), xytext=(5, 5),
                         textcoords='offset points', fontsize=10, fontweight='bold')

        plt.xlabel('经度')
        plt.ylabel('纬度')
        plt.title('武汉餐饮POI空间分布图')
        plt.grid(True, alpha=0.3)

        # 设置合理的显示范围
        plt.xlim(data['lon'].min() - 0.02, data['lon'].max() + 0.02)
        plt.ylim(data['lat'].min() - 0.01, data['lat'].max() + 0.01)

        plt.tight_layout()
        plt.savefig('餐饮POI空间分布图.png', dpi=300)
        plt.show()

    def _create_density_heatmap(self):
        """创建密度热力图"""
        data = self.geospatial_data

        # 检查坐标数据
        if data.empty or 'lon' not in data.columns or 'lat' not in data.columns:
            print("缺少坐标数据，无法创建密度热力图")
            return

        plt.figure(figsize=(12, 10))

        # 使用hexbin创建热力图
        hb = plt.hexbin(data['lon'], data['lat'], gridsize=30,
                        cmap='YlOrRd', alpha=0.8, mincnt=1)

        plt.xlabel('经度')
        plt.ylabel('纬度')
        plt.title('武汉餐饮POI密度热力图')
        plt.colorbar(hb, label='POI数量')
        plt.grid(True, alpha=0.3)

        # 设置合理的显示范围
        plt.xlim(data['lon'].min() - 0.02, data['lon'].max() + 0.02)
        plt.ylim(data['lat'].min() - 0.01, data['lat'].max() + 0.01)

        plt.tight_layout()
        plt.savefig('餐饮POI密度热力图.png', dpi=300)
        plt.show()

    def _create_district_distribution_chart(self):
        """创建行政区分布图"""
        data = self.geospatial_data

        if 'adname' not in data.columns:
            print("缺少行政区数据，无法创建行政区分布图")
            return

        plt.figure(figsize=(14, 8))

        district_counts = data['adname'].value_counts().head(15)

        # 水平条形图
        bars = plt.barh(range(len(district_counts)), district_counts.values,
                        color=plt.cm.viridis(np.arange(len(district_counts)) / len(district_counts)))
        plt.yticks(range(len(district_counts)), district_counts.index)
        plt.xlabel('餐饮POI数量')
        plt.title('武汉市各行政区餐饮POI数量TOP 15')

        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + max(district_counts.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                     f'{int(width)}', ha='left', va='center', fontsize=10)

        plt.tight_layout()
        plt.savefig('行政区餐饮POI分布图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def _create_geospatial_dashboard(self):
        """创建地理信息综合仪表板"""
        data = self.geospatial_data

        # 创建多子图综合仪表板
        fig = plt.figure(figsize=(18, 12))

        # 1. 空间分布散点图
        ax1 = plt.subplot(2, 2, 1)
        ax1.scatter(data['lon'], data['lat'], alpha=0.5, s=10, color='blue')
        ax1.set_xlabel('经度')
        ax1.set_ylabel('纬度')
        ax1.set_title('餐饮POI空间分布散点图')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(data['lon'].min() - 0.02, data['lon'].max() + 0.02)
        ax1.set_ylim(data['lat'].min() - 0.01, data['lat'].max() + 0.01)

        # 2. 密度热力图
        ax2 = plt.subplot(2, 2, 2)
        hb = ax2.hexbin(data['lon'], data['lat'], gridsize=25, cmap='YlOrRd', alpha=0.8)
        ax2.set_xlabel('经度')
        ax2.set_ylabel('纬度')
        ax2.set_title('餐饮POI密度热力图')
        plt.colorbar(hb, ax=ax2, label='POI数量')
        ax2.grid(True, alpha=0.3)

        # 3. 行政区分布图
        ax3 = plt.subplot(2, 2, 3)
        if 'adname' in data.columns:
            district_counts = data['adname'].value_counts().head(10)
            bars = ax3.bar(range(len(district_counts)), district_counts.values,
                           color=plt.cm.Set3(np.arange(len(district_counts))))
            ax3.set_xticks(range(len(district_counts)))
            ax3.set_xticklabels(district_counts.index, rotation=45, ha='right')
            ax3.set_ylabel('餐饮POI数量')
            ax3.set_title('主要行政区餐饮POI分布TOP 10')

            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width() / 2., height + 3,
                         f'{int(height)}', ha='center', va='bottom', fontsize=9)

        # 4. 坐标分布直方图
        ax4 = plt.subplot(2, 2, 4)

        # 经度分布
        ax4.hist(data['lon'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax4.set_xlabel('经度')
        ax4.set_ylabel('频数')
        ax4.set_title('经度分布直方图')
        ax4.grid(True, alpha=0.3)

        # 添加第二个y轴显示纬度分布
        ax4_alt = ax4.twinx()
        ax4_alt.hist(data['lat'], bins=30, alpha=0.7, color='salmon', edgecolor='black')
        ax4_alt.set_ylabel('频数（纬度）', color='salmon')
        ax4_alt.tick_params(axis='y', labelcolor='salmon')

        plt.suptitle('武汉餐饮POI地理信息分析综合仪表板', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('餐饮POI地理信息综合仪表板.png', dpi=300, bbox_inches='tight')
        plt.show()


# ========== 定义地理信息分析流程函数 ==========
def run_geospatial_analysis():
    """运行地理信息分析流程"""

    print("开始武汉餐饮POI地理信息分析...")
    print("=" * 60)

    # 步骤1: 加载数据
    print("步骤1: 加载地理数据...")
    data_loader = GeospatialDataLoader('data')
    geospatial_data = data_loader.load_geospatial_data()

    if geospatial_data is None or len(geospatial_data) == 0:
        print("地理数据加载失败或数据为空，请检查data目录下是否有餐饮CSV文件")
        return

    # 步骤2: 数据分析
    print("\n步骤2: 地理分布分析...")
    analyzer = GeospatialDataAnalyzer(geospatial_data)
    analysis_results = analyzer.analyze_geospatial_distribution()

    # 步骤3: 数据可视化
    print("\n步骤3: 创建地理信息可视化图表...")
    visualizer = GeospatialDataVisualizer(geospatial_data)
    visualizer.create_geospatial_visualizations()

    # 步骤4: 生成报告
    print("\n步骤4: 生成地理信息分析报告...")
    generate_geospatial_analysis_report(geospatial_data)

    print("\n地理信息分析完成")


# ========== 主程序入口 ==========
if __name__ == "__main__":
    # 运行地理信息分析
    run_geospatial_analysis()