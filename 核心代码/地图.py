import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap, MarkerCluster, MiniMap
import warnings
import os
import math

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ========== 坐标转换类 ==========
class CoordinateTransformer:
    """坐标转换类 - 实现常见的坐标系转换"""

    def __init__(self):
        # 定义坐标系常量
        self.PI = math.pi
        self.A = 6378245.0  # WGS-84长半轴
        self.EE = 0.00669342162296594323  # WGS-84偏心率平方

    def out_of_china(self, lon, lat):
        """判断坐标是否在中国境外"""
        if lon < 72.004 or lon > 137.8347:
            return True
        if lat < 0.8293 or lat > 55.8271:
            return True
        return False

    def transform_lat(self, lon, lat):
        """纬度转换"""
        ret = -100.0 + 2.0 * lon + 3.0 * lat + 0.2 * lat * lat + 0.1 * lon * lat + 0.2 * math.sqrt(abs(lon))
        ret += (20.0 * math.sin(6.0 * lon * self.PI) + 20.0 * math.sin(2.0 * lon * self.PI)) * 2.0 / 3.0
        ret += (20.0 * math.sin(lat * self.PI) + 40.0 * math.sin(lat / 3.0 * self.PI)) * 2.0 / 3.0
        ret += (160.0 * math.sin(lat / 12.0 * self.PI) + 320 * math.sin(lat * self.PI / 30.0)) * 2.0 / 3.0
        return ret

    def transform_lon(self, lon, lat):
        """经度转换"""
        ret = 300.0 + lon + 2.0 * lat + 0.1 * lon * lon + 0.1 * lon * lat + 0.1 * math.sqrt(abs(lon))
        ret += (20.0 * math.sin(6.0 * lon * self.PI) + 20.0 * math.sin(2.0 * lon * self.PI)) * 2.0 / 3.0
        ret += (20.0 * math.sin(lon * self.PI) + 40.0 * math.sin(lon / 3.0 * self.PI)) * 2.0 / 3.0
        ret += (150.0 * math.sin(lon / 12.0 * self.PI) + 300.0 * math.sin(lon / 30.0 * self.PI)) * 2.0 / 3.0
        return ret

    def wgs84_to_gcj02(self, lon, lat):
        """WGS-84转GCJ-02(火星坐标系)

        Args:
            lon: WGS-84经度
            lat: WGS-84纬度

        Returns:
            tuple: (gcj02_lon, gcj02_lat)
        """
        if self.out_of_china(lon, lat):
            return lon, lat

        dlat = self.transform_lat(lon - 105.0, lat - 35.0)
        dlon = self.transform_lon(lon - 105.0, lat - 35.0)

        radlat = lat / 180.0 * self.PI
        magic = math.sin(radlat)
        magic = 1 - self.EE * magic * magic
        sqrtmagic = math.sqrt(magic)

        dlat = (dlat * 180.0) / ((self.A * (1 - self.EE)) / (magic * sqrtmagic) * self.PI)
        dlon = (dlon * 180.0) / (self.A / sqrtmagic * math.cos(radlat) * self.PI)

        gcj_lat = lat + dlat
        gcj_lon = lon + dlon

        return gcj_lon, gcj_lat

    def gcj02_to_wgs84(self, lon, lat):
        """GCJ-02转WGS-84

        Args:
            lon: GCJ-02经度
            lat: GCJ-02纬度

        Returns:
            tuple: (wgs84_lon, wgs84_lat)
        """
        if self.out_of_china(lon, lat):
            return lon, lat

        # 第一次转换
        dlat = self.transform_lat(lon - 105.0, lat - 35.0)
        dlon = self.transform_lon(lon - 105.0, lat - 35.0)

        radlat = lat / 180.0 * self.PI
        magic = math.sin(radlat)
        magic = 1 - self.EE * magic * magic
        sqrtmagic = math.sqrt(magic)

        dlat = (dlat * 180.0) / ((self.A * (1 - self.EE)) / (magic * sqrtmagic) * self.PI)
        dlon = (dlon * 180.0) / (self.A / sqrtmagic * math.cos(radlat) * self.PI)

        wgs_lat = lat - dlat
        wgs_lon = lon - dlon

        # 第二次转换（迭代一次提高精度）
        dlat2 = self.transform_lat(wgs_lon - 105.0, wgs_lat - 35.0)
        dlon2 = self.transform_lon(wgs_lon - 105.0, wgs_lat - 35.0)

        dlat2 = (dlat2 * 180.0) / ((self.A * (1 - self.EE)) / (magic * sqrtmagic) * self.PI)
        dlon2 = (dlon2 * 180.0) / (self.A / sqrtmagic * math.cos(radlat) * self.PI)

        wgs_lat = lat - dlat2
        wgs_lon = lon - dlon2

        return wgs_lon, wgs_lat

    def gcj02_to_bd09(self, lon, lat):
        """GCJ-02转BD-09(百度坐标系)

        Args:
            lon: GCJ-02经度
            lat: GCJ-02纬度

        Returns:
            tuple: (bd09_lon, bd09_lat)
        """
        x_pi = 3.14159265358979324 * 3000.0 / 180.0
        x = lon
        y = lat
        z = math.sqrt(x * x + y * y) + 0.00002 * math.sin(y * x_pi)
        theta = math.atan2(y, x) + 0.000003 * math.cos(x * x_pi)
        bd_lon = z * math.cos(theta) + 0.0065
        bd_lat = z * math.sin(theta) + 0.006
        return bd_lon, bd_lat

    def bd09_to_gcj02(self, lon, lat):
        """BD-09转GCJ-02

        Args:
            lon: BD-09经度
            lat: BD-09纬度

        Returns:
            tuple: (gcj02_lon, gcj02_lat)
        """
        x_pi = 3.14159265358979324 * 3000.0 / 180.0
        x = lon - 0.0065
        y = lat - 0.006
        z = math.sqrt(x * x + y * y) - 0.00002 * math.sin(y * x_pi)
        theta = math.atan2(y, x) - 0.000003 * math.cos(x * x_pi)
        gcj_lon = z * math.cos(theta)
        gcj_lat = z * math.sin(theta)
        return gcj_lon, gcj_lat

    def wgs84_to_bd09(self, lon, lat):
        """WGS-84转BD-09

        Args:
            lon: WGS-84经度
            lat: WGS-84纬度

        Returns:
            tuple: (bd09_lon, bd09_lat)
        """
        # 先转GCJ-02，再转BD-09
        gcj_lon, gcj_lat = self.wgs84_to_gcj02(lon, lat)
        return self.gcj02_to_bd09(gcj_lon, gcj_lat)

    def bd09_to_wgs84(self, lon, lat):
        """BD-09转WGS-84

        Args:
            lon: BD-09经度
            lat: BD-09纬度

        Returns:
            tuple: (wgs84_lon, wgs84_lat)
        """
        # 先转GCJ-02，再转WGS-84
        gcj_lon, gcj_lat = self.bd09_to_gcj02(lon, lat)
        return self.gcj02_to_wgs84(gcj_lon, gcj_lat)

    @staticmethod
    def dms_to_decimal(degrees, minutes=0, seconds=0, direction=''):
        """度分秒转十进制

        Args:
            degrees: 度
            minutes: 分
            seconds: 秒
            direction: 方向 (N, S, E, W)

        Returns:
            float: 十进制坐标
        """
        decimal = degrees + minutes / 60 + seconds / 3600

        # 处理方向
        if direction in ['S', 's', 'W', 'w']:
            decimal = -decimal

        return decimal

    @staticmethod
    def decimal_to_dms(decimal, is_lat=True):
        """十进制转度分秒

        Args:
            decimal: 十进制坐标
            is_lat: 是否为纬度

        Returns:
            tuple: (度, 分, 秒, 方向)
        """
        # 确定方向
        if is_lat:
            direction = 'N' if decimal >= 0 else 'S'
        else:
            direction = 'E' if decimal >= 0 else 'W'

        # 取绝对值
        decimal = abs(decimal)

        # 计算度、分、秒
        degrees = int(decimal)
        minutes_decimal = (decimal - degrees) * 60
        minutes = int(minutes_decimal)
        seconds = (minutes_decimal - minutes) * 60

        return degrees, minutes, seconds, direction

    @staticmethod
    def format_coordinate(decimal, is_lat=True, precision=6):
        """格式化坐标输出

        Args:
            decimal: 十进制坐标
            is_lat: 是否为纬度
            precision: 小数位数

        Returns:
            str: 格式化后的坐标字符串
        """
        if is_lat:
            direction = 'N' if decimal >= 0 else 'S'
        else:
            direction = 'E' if decimal >= 0 else 'W'

        return f"{abs(decimal):.{precision}f}°{direction}"

    def batch_transform(self, df, src_coord='wgs84', tgt_coord='gcj02',
                        lon_col='lon', lat_col='lat'):
        """批量转换坐标

        Args:
            df: 包含坐标的DataFrame
            src_coord: 源坐标系 ('wgs84', 'gcj02', 'bd09')
            tgt_coord: 目标坐标系 ('wgs84', 'gcj02', 'bd09')
            lon_col: 经度列名
            lat_col: 纬度列名

        Returns:
            DataFrame: 转换后的DataFrame
        """
        if df.empty or lon_col not in df.columns or lat_col not in df.columns:
            return df

        # 创建新列名
        new_lon_col = f"{lon_col}_{tgt_coord}"
        new_lat_col = f"{lat_col}_{tgt_coord}"

        # 转换函数映射
        transform_map = {
            ('wgs84', 'gcj02'): self.wgs84_to_gcj02,
            ('gcj02', 'wgs84'): self.gcj02_to_wgs84,
            ('wgs84', 'bd09'): self.wgs84_to_bd09,
            ('bd09', 'wgs84'): self.bd09_to_wgs84,
            ('gcj02', 'bd09'): self.gcj02_to_bd09,
            ('bd09', 'gcj02'): self.bd09_to_gcj02,
        }

        transform_func = transform_map.get((src_coord, tgt_coord))

        if not transform_func:
            # 相同坐标系，不需要转换
            df[new_lon_col] = df[lon_col]
            df[new_lat_col] = df[lat_col]
            return df

        # 批量转换
        transformed_coords = []
        for _, row in df.iterrows():
            if pd.notnull(row[lon_col]) and pd.notnull(row[lat_col]):
                try:
                    new_lon, new_lat = transform_func(row[lon_col], row[lat_col])
                    transformed_coords.append((new_lon, new_lat))
                except Exception as e:
                    print(f"转换坐标失败: ({row[lon_col]}, {row[lat_col]}) - {e}")
                    transformed_coords.append((row[lon_col], row[lat_col]))
            else:
                transformed_coords.append((np.nan, np.nan))

        # 添加新列
        df[new_lon_col] = [coord[0] for coord in transformed_coords]
        df[new_lat_col] = [coord[1] for coord in transformed_coords]

        print(f"坐标转换完成: {src_coord} -> {tgt_coord}")
        print(f"原始列: {lon_col}, {lat_col}")
        print(f"新列: {new_lon_col}, {new_lat_col}")

        return df


# ========== 基础地图生成类 ==========
class WuhanMapGenerator:
    """武汉市地图生成器"""

    def __init__(self):
        # 武汉市中心坐标
        self.center = [30.58, 114.29]
        # 武汉行政边界近似坐标（简化版）
        self.boundary_coords = [
            [30.8, 114.0],  # 西北角
            [30.8, 114.6],  # 东北角
            [30.3, 114.6],  # 东南角
            [30.3, 114.0],  # 西南角
            [30.8, 114.0]  # 闭合
        ]

    def create_base_map(self, zoom_start=11):
        """创建基础武汉市地图"""

        # 创建地图
        wuhan_map = folium.Map(
            location=self.center,
            zoom_start=zoom_start,
            tiles='OpenStreetMap',
            control_scale=True
        )

        # 添加武汉市边界（多边形）
        folium.Polygon(
            locations=self.boundary_coords,
            color='blue',
            weight=2,
            fill=True,
            fill_color='blue',
            fill_opacity=0.1,
            popup='武汉市边界'
        ).add_to(wuhan_map)

        # 添加图层控制
        folium.LayerControl().add_to(wuhan_map)

        return wuhan_map


# ========== POI数据处理类 ==========
class POIDataProcessor:
    """POI数据处理类"""

    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.all_data = None
        self.coord_transformer = CoordinateTransformer()

    def detect_coordinate_system(self, sample_size=100):
        """自动检测坐标系类型

        通过分析坐标分布特征，尝试判断数据使用的坐标系

        Returns:
            str: 检测到的坐标系 ('wgs84', 'gcj02', 'bd09', 'unknown')
        """
        if self.all_data is None or len(self.all_data) == 0:
            print("没有数据可用于坐标系检测")
            return 'unknown'

        # 采样数据进行分析
        sample_data = self.all_data.sample(min(sample_size, len(self.all_data)))

        # 检查是否有明显的坐标偏移（中国境内）
        china_bounds = {
            'lon_min': 73.66, 'lon_max': 135.05,
            'lat_min': 3.86, 'lat_max': 53.55
        }

        # 统计在正常范围内的坐标比例
        in_china_count = 0
        in_wuhan_count = 0

        for _, row in sample_data.iterrows():
            lon, lat = row['lon'], row['lat']

            # 检查是否在中国范围内
            if (china_bounds['lon_min'] <= lon <= china_bounds['lon_max'] and
                    china_bounds['lat_min'] <= lat <= china_bounds['lat_max']):
                in_china_count += 1

                # 检查是否在武汉范围内
                if (114.0 <= lon <= 115.0 and 30.3 <= lat <= 31.0):
                    in_wuhan_count += 1

        china_ratio = in_china_count / len(sample_data)
        wuhan_ratio = in_wuhan_count / len(sample_data)

        print(f"坐标系检测结果:")
        print(f"  中国范围内坐标比例: {china_ratio:.2%}")
        print(f"  武汉范围内坐标比例: {wuhan_ratio:.2%}")

        if wuhan_ratio > 0.8:
            print("  检测结果: 数据可能已经是WGS-84或武汉本地坐标系")
            return 'wgs84'
        elif china_ratio > 0.8:
            print("  检测结果: 数据可能在中国坐标系中，需要进一步分析")
            return 'unknown'
        else:
            print("  检测结果: 数据可能使用其他坐标系或坐标有误")
            return 'unknown'

    def load_all_poi_data(self, coordinate_system='auto'):
        """加载所有POI数据

        Args:
            coordinate_system: 坐标系类型 ('auto', 'wgs84', 'gcj02', 'bd09')
        """
        data_frames = []

        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv'):
                file_path = os.path.join(self.data_dir, filename)

                # 提取POI类型
                if '餐饮' in filename:
                    poi_type = '餐饮'
                elif '酒店' in filename:
                    poi_type = '酒店'
                elif '商场' in filename:
                    poi_type = '商场'
                elif '超市' in filename:
                    poi_type = '超市'
                elif '银行' in filename:
                    poi_type = '银行'
                elif '医院' in filename:
                    poi_type = '医院'
                elif '学校' in filename:
                    poi_type = '学校'
                elif '公园' in filename:
                    poi_type = '公园'
                else:
                    poi_type = '其他'

                try:
                    df = pd.read_csv(file_path, encoding='utf-8-sig')
                    df['poi_type'] = poi_type
                    df['source_file'] = filename  # 记录来源文件

                    # 检查是否包含坐标列
                    if 'lon' not in df.columns or 'lat' not in df.columns:
                        # 尝试查找其他可能的坐标列名
                        possible_lon_cols = ['lon', 'longitude', 'lng', '经度']
                        possible_lat_cols = ['lat', 'latitude', '纬度']

                        for lon_col in possible_lon_cols:
                            if lon_col in df.columns:
                                df['lon'] = df[lon_col]
                                break

                        for lat_col in possible_lat_cols:
                            if lat_col in df.columns:
                                df['lat'] = df[lat_col]
                                break

                    data_frames.append(df)
                    print(f"已加载: {filename} ({len(df)} 条记录)")

                except Exception as e:
                    print(f"加载文件 {filename} 时出错: {e}")

        if data_frames:
            self.all_data = pd.concat(data_frames, ignore_index=True)
            print(f"总计加载 {len(self.all_data)} 条POI数据")
            print(f"包含 {self.all_data['poi_type'].nunique()} 种POI类型")

            # 自动检测坐标系
            if coordinate_system == 'auto':
                detected_system = self.detect_coordinate_system()
                print(f"自动检测坐标系: {detected_system}")
            else:
                print(f"指定坐标系: {coordinate_system}")

            return True
        else:
            print("未找到CSV文件或加载失败")
            return False

    def clean_poi_data(self, convert_to_wgs84=True, src_coord_system='gcj02'):
        """清洗POI数据

        Args:
            convert_to_wgs84: 是否转换为WGS-84坐标系
            src_coord_system: 源坐标系类型 ('wgs84', 'gcj02', 'bd09')
        """
        if self.all_data is None:
            print("请先加载数据")
            return

        print("开始清洗POI数据...")
        original_count = len(self.all_data)

        # 1. 去除重复记录
        if 'id' in self.all_data.columns:
            self.all_data = self.all_data.drop_duplicates(subset=['id'], keep='first')
        else:
            # 如果没有id列，使用所有列判断重复
            self.all_data = self.all_data.drop_duplicates()
        print(f"去除重复记录: {original_count - len(self.all_data)} 条")

        # 2. 处理缺失值
        if 'address' in self.all_data.columns:
            self.all_data['address'] = self.all_data['address'].fillna('未知地址')
        if 'business_area' in self.all_data.columns:
            self.all_data['business_area'] = self.all_data['business_area'].fillna('未知区域')
        if 'tel' in self.all_data.columns:
            self.all_data['tel'] = self.all_data['tel'].fillna('未知')
        if 'adname' in self.all_data.columns:
            self.all_data['adname'] = self.all_data['adname'].fillna('未知行政区')

        # 3. 坐标转换（如果需要）
        if convert_to_wgs84 and src_coord_system != 'wgs84':
            print(f"正在将坐标从 {src_coord_system} 转换为 WGS-84...")
            self.all_data = self.coord_transformer.batch_transform(
                self.all_data,
                src_coord=src_coord_system,
                tgt_coord='wgs84',
                lon_col='lon',
                lat_col='lat'
            )

        # 4. 清洗坐标数据 - 只保留武汉范围内的坐标
        before_coord = len(self.all_data)

        # 确定要使用的坐标列
        lon_col = 'lon_wgs84' if 'lon_wgs84' in self.all_data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in self.all_data.columns else 'lat'

        # 武汉范围（WGS-84坐标系）
        wuhan_bounds = {
            'lon_min': 114.0, 'lon_max': 115.0,
            'lat_min': 30.3, 'lat_max': 31.0
        }

        valid_mask = (
                self.all_data[lon_col].notnull() &
                self.all_data[lat_col].notnull() &
                (self.all_data[lon_col] >= wuhan_bounds['lon_min']) &
                (self.all_data[lon_col] <= wuhan_bounds['lon_max']) &
                (self.all_data[lat_col] >= wuhan_bounds['lat_min']) &
                (self.all_data[lat_col] <= wuhan_bounds['lat_max'])
        )

        self.all_data = self.all_data[valid_mask]
        print(f"移除无效坐标记录: {before_coord - len(self.all_data)} 条")

        # 5. 坐标精度处理（可选）
        if 'lon' in self.all_data.columns and 'lat' in self.all_data.columns:
            # 保留6位小数精度
            self.all_data['lon'] = self.all_data['lon'].round(6)
            self.all_data['lat'] = self.all_data['lat'].round(6)

            # 如果有转换后的列，也进行精度处理
            if 'lon_wgs84' in self.all_data.columns:
                self.all_data['lon_wgs84'] = self.all_data['lon_wgs84'].round(6)
                self.all_data['lat_wgs84'] = self.all_data['lat_wgs84'].round(6)

        print(f"清洗后剩余记录数: {len(self.all_data)}")

        # 6. 数据质量报告
        self._data_quality_summary()

        return self.all_data

    def _data_quality_summary(self):
        """数据质量摘要报告"""
        if self.all_data is None:
            return

        print("\n" + "=" * 60)
        print("数据质量摘要")
        print("=" * 60)

        # 坐标统计
        lon_col = 'lon_wgs84' if 'lon_wgs84' in self.all_data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in self.all_data.columns else 'lat'

        if lon_col in self.all_data.columns and lat_col in self.all_data.columns:
            valid_coords = self.all_data[self.all_data[lon_col].notnull() & self.all_data[lat_col].notnull()]
            print(f"有效坐标数量: {len(valid_coords)}")
            print(f"坐标完整率: {len(valid_coords) / len(self.all_data) * 100:.1f}%")

            if len(valid_coords) > 0:
                print(f"经度范围: {valid_coords[lon_col].min():.6f} - {valid_coords[lon_col].max():.6f}")
                print(f"纬度范围: {valid_coords[lat_col].min():.6f} - {valid_coords[lat_col].max():.6f}")
                print(f"中心点: ({valid_coords[lon_col].mean():.6f}, {valid_coords[lat_col].mean():.6f})")

        # POI类型统计
        if 'poi_type' in self.all_data.columns:
            print(f"\nPOI类型分布:")
            type_counts = self.all_data['poi_type'].value_counts()
            for poi_type, count in type_counts.items():
                print(f"  {poi_type}: {count}个")

        # 行政区统计
        if 'adname' in self.all_data.columns:
            print(f"\n涉及行政区数量: {self.all_data['adname'].nunique()}")
            top_districts = self.all_data['adname'].value_counts().head(5)
            print("Top 5行政区:")
            for i, (district, count) in enumerate(top_districts.items(), 1):
                print(f"  {i}. {district}: {count}个")

        print("=" * 60)

    def get_poi_statistics(self):
        """获取POI统计信息"""
        if self.all_data is None:
            return None

        stats = {}

        # 各类型POI数量
        if 'poi_type' in self.all_data.columns:
            stats['type_counts'] = self.all_data['poi_type'].value_counts()

        # 各行政区POI数量
        if 'adname' in self.all_data.columns:
            stats['district_counts'] = self.all_data['adname'].value_counts()

        # 坐标统计
        lon_col = 'lon_wgs84' if 'lon_wgs84' in self.all_data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in self.all_data.columns else 'lat'

        if lon_col in self.all_data.columns and lat_col in self.all_data.columns:
            stats['coord_stats'] = {
                'min_lon': self.all_data[lon_col].min(),
                'max_lon': self.all_data[lon_col].max(),
                'min_lat': self.all_data[lat_col].min(),
                'max_lat': self.all_data[lat_col].max(),
                'center_lon': self.all_data[lon_col].mean(),
                'center_lat': self.all_data[lat_col].mean()
            }

        return stats

    def convert_coordinates(self, src_coord='wgs84', tgt_coord='gcj02'):
        """转换坐标系

        Args:
            src_coord: 源坐标系
            tgt_coord: 目标坐标系

        Returns:
            DataFrame: 转换后的数据
        """
        if self.all_data is None:
            print("请先加载数据")
            return None

        print(f"正在转换坐标系: {src_coord} -> {tgt_coord}")

        # 确定源坐标列
        lon_col = 'lon'
        lat_col = 'lat'

        if src_coord == 'wgs84' and 'lon_wgs84' in self.all_data.columns:
            lon_col = 'lon_wgs84'
            lat_col = 'lat_wgs84'

        # 执行转换
        self.all_data = self.coord_transformer.batch_transform(
            self.all_data,
            src_coord=src_coord,
            tgt_coord=tgt_coord,
            lon_col=lon_col,
            lat_col=lat_col
        )

        return self.all_data

    def save_processed_data(self, output_file='processed_poi_data.csv'):
        """保存处理后的数据

        Args:
            output_file: 输出文件名
        """
        if self.all_data is None:
            print("没有数据可保存")
            return

        self.all_data.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"处理后的数据已保存到: {output_file}")
        print(f"文件大小: {os.path.getsize(output_file) / 1024:.1f} KB")


# ========== 综合地图可视化类 ==========
class WuhanPOIVisualizer:
    """武汉市POI综合可视化类"""

    def __init__(self, processor):
        self.processor = processor
        self.map_generator = WuhanMapGenerator()

    def create_simple_maps(self):
        """创建简化版的地图可视化"""

        if self.processor.all_data is None:
            return

        # 1. 创建基础POI分布图
        self.create_base_poi_map()

        # 2. 创建POI热力图
        self.create_poi_heatmap()

        # 3. 创建POI聚类地图
        self.create_poi_cluster_map()

        # 4. 创建简单的交互式地图
        self.create_simple_interactive_map()

    def create_base_poi_map(self):
        """创建基础POI分布图"""
        data = self.processor.all_data

        # 创建基础地图
        base_map = self.map_generator.create_base_map(zoom_start=11)

        # 定义类别颜色
        category_colors = {
            '餐饮': 'red',
            '酒店': 'blue',
            '商场': 'green',
            '超市': 'orange',
            '银行': 'purple',
            '医院': 'pink',
            '学校': 'darkblue',
            '公园': 'darkgreen'
        }

        # 为每个类别创建单独的图层
        for category, color in category_colors.items():
            # 获取该类别的数据
            if 'poi_type' in data.columns:
                category_data = data[data['poi_type'] == category]
            else:
                category_data = pd.DataFrame()  # 空DataFrame

            if len(category_data) > 0:
                # 创建该类别的图层组
                category_group = folium.FeatureGroup(name=f'{category} ({len(category_data)}个)')

                # 添加标记（抽样显示，避免过多）
                sample_size = min(200, len(category_data))
                sample_data = category_data.sample(sample_size) if len(category_data) > sample_size else category_data

                # 确定坐标列
                lon_col = 'lon_wgs84' if 'lon_wgs84' in sample_data.columns else 'lon'
                lat_col = 'lat_wgs84' if 'lat_wgs84' in sample_data.columns else 'lat'

                for _, row in sample_data.iterrows():
                    if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                        name = row.get('name', '未知')
                        address = row.get('address', '未知地址')
                        adname = row.get('adname', '未知行政区')
                        tel = row.get('tel', '未知')

                        popup_content = f"""
                        <div style="font-family: Arial; font-size: 12px;">
                        <b>{name}</b><br>
                        类型: {category}<br>
                        地址: {address}<br>
                        行政区: {adname}<br>
                        电话: {tel}
                        </div>
                        """

                        folium.CircleMarker(
                            location=[row[lat_col], row[lon_col]],
                            radius=5,
                            popup=folium.Popup(popup_content, max_width=300),
                            color=color,
                            fill=True,
                            fill_color=color,
                            fill_opacity=0.7,
                            weight=1
                        ).add_to(category_group)

                # 将图层组添加到地图
                category_group.add_to(base_map)

        # 添加图层控制
        folium.LayerControl().add_to(base_map)

        return base_map

    def create_poi_heatmap(self):
        """创建POI热力图"""
        data = self.processor.all_data

        # 创建基础地图
        heatmap = folium.Map(
            location=self.map_generator.center,
            zoom_start=11,
            tiles='CartoDB dark_matter'
        )

        # 准备热力图数据
        heat_data = []

        # 确定坐标列
        lon_col = 'lon_wgs84' if 'lon_wgs84' in data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in data.columns else 'lat'

        for _, row in data.iterrows():
            if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                heat_data.append([row[lat_col], row[lon_col]])

        # 添加热力图
        HeatMap(
            heat_data,
            radius=15,
            blur=10,
            max_zoom=1,
            gradient={0.2: 'blue', 0.4: 'lime', 0.6: 'yellow', 1.0: 'red'}
        ).add_to(heatmap)

        return heatmap

    def create_poi_cluster_map(self):
        """创建POI聚类地图"""
        data = self.processor.all_data

        # 创建基础地图
        cluster_map = folium.Map(
            location=self.map_generator.center,
            zoom_start=11,
            tiles='OpenStreetMap'
        )

        # 为所有POI创建一个聚类图层
        marker_cluster = MarkerCluster(name=f'所有POI ({len(data)}个)')

        # 定义类别颜色
        category_colors = {
            '餐饮': 'red',
            '酒店': 'blue',
            '商场': 'green',
            '超市': 'orange',
            '银行': 'purple',
            '医院': 'pink',
            '学校': 'darkblue',
            '公园': 'darkgreen'
        }

        # 添加标记（抽样显示，避免过多）
        sample_size = min(500, len(data))
        sample_data = data.sample(sample_size) if len(data) > sample_size else data

        # 确定坐标列
        lon_col = 'lon_wgs84' if 'lon_wgs84' in sample_data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in sample_data.columns else 'lat'

        for _, row in sample_data.iterrows():
            if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                poi_type = row.get('poi_type', '其他')
                color = category_colors.get(poi_type, 'gray')

                name = row.get('name', '未知')
                address = row.get('address', '未知地址')
                adname = row.get('adname', '未知行政区')
                tel = row.get('tel', '未知')

                popup_content = f"""
                <div style="font-family: Arial; font-size: 12px;">
                <b>{name}</b><br>
                类型: {poi_type}<br>
                地址: {address}<br>
                行政区: {adname}<br>
                电话: {tel}
                </div>
                """

                folium.Marker(
                    location=[row[lat_col], row[lon_col]],
                    popup=folium.Popup(popup_content, max_width=300),
                    icon=folium.Icon(color=color, icon='info-sign')
                ).add_to(marker_cluster)

        # 将聚类图层添加到地图
        marker_cluster.add_to(cluster_map)

        # 添加按类别的聚类图层
        if 'poi_type' in data.columns:
            for category, color in category_colors.items():
                category_data = data[data['poi_type'] == category]

                if len(category_data) > 0:
                    category_cluster = MarkerCluster(name=f'{category} ({len(category_data)}个)')

                    # 抽样显示
                    sample_size = min(200, len(category_data))
                    sample_category_data = category_data.sample(sample_size) if len(
                        category_data) > sample_size else category_data

                    for _, row in sample_category_data.iterrows():
                        if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                            name = row.get('name', '未知')
                            address = row.get('address', '未知地址')
                            adname = row.get('adname', '未知行政区')
                            tel = row.get('tel', '未知')

                            popup_content = f"""
                            <div style="font-family: Arial; font-size: 12px;">
                            <b>{name}</b><br>
                            类型: {category}<br>
                            地址: {address}<br>
                            行政区: {adname}<br>
                            电话: {tel}
                            </div>
                            """

                            folium.Marker(
                                location=[row[lat_col], row[lon_col]],
                                popup=folium.Popup(popup_content, max_width=300),
                                icon=folium.Icon(color=color, icon='info-sign')
                            ).add_to(category_cluster)

                    category_cluster.add_to(cluster_map)

        # 添加图层控制
        folium.LayerControl().add_to(cluster_map)

        return cluster_map

    def create_simple_interactive_map(self):
        """创建简单的交互式POI探索地图"""
        data = self.processor.all_data

        # 创建交互式地图
        explore_map = folium.Map(
            location=self.map_generator.center,
            zoom_start=12,
            tiles='OpenStreetMap'
        )

        # 添加一个总的聚类图层
        all_marker_cluster = MarkerCluster(name='所有POI')

        # 添加标记（限制数量以提高性能）
        max_markers = 1000
        if len(data) > max_markers:
            display_data = data.sample(max_markers)
        else:
            display_data = data

        # 确定坐标列
        lon_col = 'lon_wgs84' if 'lon_wgs84' in display_data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in display_data.columns else 'lat'

        # 定义类别颜色
        category_colors = {
            '餐饮': 'red',
            '酒店': 'blue',
            '商场': 'green',
            '超市': 'orange',
            '银行': 'purple',
            '医院': 'pink',
            '学校': 'darkblue',
            '公园': 'darkgreen'
        }

        for _, row in display_data.iterrows():
            if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                poi_type = row.get('poi_type', '其他')
                color = category_colors.get(poi_type, 'gray')

                name = row.get('name', '未知')
                address = row.get('address', '未知地址')
                adname = row.get('adname', '未知行政区')
                tel = row.get('tel', '未知')
                lat_val = row.get(lat_col, '')
                lon_val = row.get(lon_col, '')

                # 创建详细的弹出窗口内容
                popup_content = f"""
                <div style="font-family: Arial; font-size: 12px; max-width: 300px;">
                <h4 style="margin: 0 0 10px 0; color: {color};">{name}</h4>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;"><b>类型:</b></td>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;">{poi_type}</td>
                    </tr>
                    <tr>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;"><b>地址:</b></td>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;">{address}</td>
                    </tr>
                    <tr>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;"><b>行政区:</b></td>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;">{adname}</td>
                    </tr>
                    <tr>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;"><b>电话:</b></td>
                        <td style="padding: 3px; border-bottom: 1px solid #eee;">{tel}</td>
                    </tr>
                    <tr>
                        <td style="padding: 3px;"><b>坐标:</b></td>
                        <td style="padding: 3px;">{lat_val:.6f}, {lon_val:.6f}</td>
                    </tr>
                </table>
                </div>
                """

                # 创建标记
                marker = folium.Marker(
                    location=[row[lat_col], row[lon_col]],
                    popup=folium.Popup(popup_content, max_width=350),
                    icon=folium.Icon(color=color, icon='info-sign', prefix='fa')
                )

                # 添加到聚类图层
                marker.add_to(all_marker_cluster)

        # 将聚类图层添加到地图
        all_marker_cluster.add_to(explore_map)

        # 添加按类别的图层
        if 'poi_type' in data.columns:
            for category, color in category_colors.items():
                category_data = data[data['poi_type'] == category]

                if len(category_data) > 0:
                    # 创建该类别的图层组
                    category_group = folium.FeatureGroup(name=f'{category} ({len(category_data)}个)')

                    # 抽样显示
                    sample_size = min(200, len(category_data))
                    sample_data = category_data.sample(sample_size) if len(
                        category_data) > sample_size else category_data

                    for _, row in sample_data.iterrows():
                        if pd.notnull(row[lat_col]) and pd.notnull(row[lon_col]):
                            name = row.get('name', '未知')
                            folium.CircleMarker(
                                location=[row[lat_col], row[lon_col]],
                                radius=5,
                                popup=f"{name} ({category})",
                                color=color,
                                fill=True,
                                fill_color=color,
                                fill_opacity=0.6
                            ).add_to(category_group)

                    category_group.add_to(explore_map)

        # 添加图层控制
        folium.LayerControl().add_to(explore_map)

        return explore_map


# ========== 统计图表生成类 ==========
class POIChartGenerator:
    """POI统计图表生成器"""

    def __init__(self, processor):
        self.processor = processor

    def generate_basic_charts(self):
        """生成基础统计图表"""

        if self.processor.all_data is None:
            return

        data = self.processor.all_data

        # 1. POI类型分布图
        plt.figure(figsize=(12, 8))

        if 'poi_type' in data.columns:
            type_counts = data['poi_type'].value_counts()

            # 创建子图
            plt.subplot(1, 2, 1)
            bars = plt.bar(range(len(type_counts)), type_counts.values,
                           color=plt.cm.Set3(np.arange(len(type_counts)) / len(type_counts)))
            plt.xticks(range(len(type_counts)), type_counts.index, rotation=45, ha='right')
            plt.xlabel('POI类型')
            plt.ylabel('数量')
            plt.title('武汉市POI类型分布')

            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width() / 2., height + 10,
                         f'{int(height)}', ha='center', va='bottom', fontsize=9)

            # 饼图
            plt.subplot(1, 2, 2)
            wedges, texts, autotexts = plt.pie(type_counts.values, labels=type_counts.index,
                                               autopct='%1.1f%%', startangle=90,
                                               colors=plt.cm.Pastel1(np.arange(len(type_counts)) / len(type_counts)))

            # 美化文本
            for autotext in autotexts:
                autotext.set_color('black')
                autotext.set_fontsize(10)
                autotext.set_fontweight('bold')

            plt.title('POI类型占比')
        else:
            plt.text(0.5, 0.5, '没有POI类型数据', ha='center', va='center', fontsize=12)

        plt.tight_layout()
        plt.show()

        # 2. 行政区POI分布图
        plt.figure(figsize=(14, 8))

        if 'adname' in data.columns:
            district_counts = data['adname'].value_counts().head(15)

            # 水平条形图
            bars = plt.barh(range(len(district_counts)), district_counts.values,
                            color=plt.cm.viridis(np.arange(len(district_counts)) / len(district_counts)))
            plt.yticks(range(len(district_counts)), district_counts.index)
            plt.xlabel('POI数量')
            plt.title('武汉市各行政区POI数量TOP 15')

            # 添加数值标签
            for i, bar in enumerate(bars):
                width = bar.get_width()
                plt.text(width + max(district_counts.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                         f'{int(width)}', ha='left', va='center', fontsize=10)
        else:
            plt.text(0.5, 0.5, '没有行政区数据', ha='center', va='center', fontsize=12)

        plt.tight_layout()
        plt.show()

        # 3. POI空间分布散点图
        plt.figure(figsize=(14, 10))

        # 确定坐标列
        lon_col = 'lon_wgs84' if 'lon_wgs84' in data.columns else 'lon'
        lat_col = 'lat_wgs84' if 'lat_wgs84' in data.columns else 'lat'

        if lon_col in data.columns and lat_col in data.columns:
            # 按类型着色
            if 'poi_type' in data.columns:
                poi_types = data['poi_type'].unique()
                colors = plt.cm.tab20(np.arange(len(poi_types)) / len(poi_types))
                color_map = {pt: colors[i] for i, pt in enumerate(poi_types)}

                for poi_type, color in color_map.items():
                    type_data = data[data['poi_type'] == poi_type]
                    plt.scatter(type_data[lon_col], type_data[lat_col],
                                c=[color], label=poi_type, alpha=0.6, s=20)

                plt.legend(title='POI类型', bbox_to_anchor=(1.05, 1), loc='upper left')
            else:
                # 如果没有类型信息，统一颜色
                plt.scatter(data[lon_col], data[lat_col],
                            c='blue', alpha=0.6, s=20)

            plt.xlabel('经度')
            plt.ylabel('纬度')
            plt.title('武汉市POI空间分布')
            plt.grid(True, alpha=0.3)

            # 设置合理的显示范围
            plt.xlim(data[lon_col].min() - 0.02, data[lon_col].max() + 0.02)
            plt.ylim(data[lat_col].min() - 0.01, data[lat_col].max() + 0.01)
        else:
            plt.text(0.5, 0.5, '没有坐标数据', ha='center', va='center', fontsize=12)

        plt.tight_layout()
        plt.show()


# ========== 主程序 ==========
def main():
    """主程序"""

    print("=" * 60)
    print("武汉市POI数据地图可视化系统")
    print("=" * 60)

    # 1. 初始化处理器
    processor = POIDataProcessor('data')

    # 2. 加载数据（可指定坐标系）
    print("\n步骤1: 加载POI数据...")
    if not processor.load_all_poi_data(coordinate_system='auto'):
        print("数据加载失败，请检查data目录下是否有CSV文件")
        return

    # 3. 清洗数据（可指定源坐标系）
    print("\n步骤2: 清洗POI数据...")
    processor.clean_poi_data(convert_to_wgs84=True, src_coord_system='gcj02')

    # 4. 显示统计信息
    print("\n步骤3: 显示统计信息...")
    stats = processor.get_poi_statistics()
    if stats:
        if 'type_counts' in stats:
            print(f"\nPOI类型统计:")
            for poi_type, count in stats['type_counts'].items():
                print(f"  {poi_type}: {count}个")

        if 'district_counts' in stats:
            print(f"\nPOI数量最多的5个行政区:")
            for i, (district, count) in enumerate(stats['district_counts'].head(5).items()):
                print(f"  {i + 1}. {district}: {count}个")

        if 'coord_stats' in stats:
            print(f"\n坐标统计:")
            print(f"  经度范围: {stats['coord_stats']['min_lon']:.6f} - {stats['coord_stats']['max_lon']:.6f}")
            print(f"  纬度范围: {stats['coord_stats']['min_lat']:.6f} - {stats['coord_stats']['max_lat']:.6f}")
            print(f"  中心点: ({stats['coord_stats']['center_lon']:.6f}, {stats['coord_stats']['center_lat']:.6f})")

    # 5. 可选：保存处理后的数据
    print("\n步骤4: 可选步骤 - 保存处理后的数据...")
    processor.save_processed_data('processed_poi_data.csv')

    # 6. 生成统计图表
    print("\n步骤5: 生成统计图表...")
    chart_generator = POIChartGenerator(processor)
    chart_generator.generate_basic_charts()

    # 7. 创建地图可视化
    print("\n步骤6: 创建地图可视化...")
    visualizer = WuhanPOIVisualizer(processor)
    visualizer.create_simple_maps()

    print("\n分析完成")


if __name__ == "__main__":
    # 运行主程序
    main()