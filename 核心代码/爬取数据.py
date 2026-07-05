from urllib.parse import quote
from urllib import request
import json
import os
import csv
import math
import time


# ========== 坐标转换函数 ==========
def gcj02_to_wgs84(lng, lat):
    """
    GCJ-02 转换为 WGS-84
    :param lng: GCJ-02 经度
    :param lat: GCJ-02 纬度
    :return: WGS-84 坐标
    """
    if not (isinstance(lng, (int, float)) and isinstance(lat, (int, float))):
        return lng, lat

    if out_of_china(lng, lat):
        return lng, lat

    dlat = transform_lat(lng - 105.0, lat - 35.0)
    dlng = transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    mglat = lat + dlat
    mglng = lng + dlng
    return lng * 2 - mglng, lat * 2 - mglat


def gcj02_to_bd09(lng, lat):
    """
    GCJ-02 转换为 BD-09
    :param lng: GCJ-02 经度
    :param lat: GCJ-02 纬度
    :return: BD-09 坐标
    """
    if not (isinstance(lng, (int, float)) and isinstance(lat, (int, float))):
        return lng, lat

    x = lng
    y = lat
    z = math.sqrt(x * x + y * y) + 0.00002 * math.sin(y * x_pi)
    theta = math.atan2(y, x) + 0.000003 * math.cos(x * x_pi)
    bd_lng = z * math.cos(theta) + 0.0065
    bd_lat = z * math.sin(theta) + 0.006
    return bd_lng, bd_lat


def transform_lat(lng, lat):
    ret = -100.0 + 2.0 * lng + 3.0 * lat + 0.2 * lat * lat + 0.1 * lng * lat + 0.2 * math.sqrt(abs(lng))
    ret += (20.0 * math.sin(6.0 * lng * math.pi) + 20.0 * math.sin(2.0 * lng * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(lat * math.pi) + 40.0 * math.sin(lat / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(lat / 12.0 * math.pi) + 320 * math.sin(lat * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def transform_lng(lng, lat):
    ret = 300.0 + lng + 2.0 * lat + 0.1 * lng * lng + 0.1 * lng * lat + 0.1 * math.sqrt(abs(lng))
    ret += (20.0 * math.sin(6.0 * lng * math.pi) + 20.0 * math.sin(2.0 * lng * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(lng * math.pi) + 40.0 * math.sin(lng / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(lng / 12.0 * math.pi) + 300.0 * math.sin(lng / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def out_of_china(lng, lat):
    """
    判断是否在中国境内
    :param lng: 经度
    :param lat: 纬度
    :return: True 表示在国外，False 表示在国内
    """
    return not (72.004 <= lng <= 137.8347 and 0.8293 <= lat <= 55.8271)


# 坐标转换常量
x_pi = math.pi * 3000.0 / 180.0
pi = math.pi
a = 6378245.0
ee = 0.00669342162296594323

# ========== 配置参数 ==========
# 高德地图开放平台密钥
amap_web_key = 'cd6f4d10ae915cda423642afafb731fd'

# 武汉POI爬取关键字
keyword = ['餐饮', '酒店', '商场', '超市', '银行', '医院', '学校', '公园']

# 爬取城市
city = ['武汉']

# 输出数据坐标系
# 1为高德GCJ02坐标系，2WGS84坐标系，3百度BD09坐标系
coord = 2

# 高德API URL
poi_search_url = "http://restapi.amap.com/v3/place/text"


def getpois(cityname, keywords):
    """根据城市名称和分类关键字获取POI数据"""
    i = 1
    poilist = []
    total_count = 0
    max_pages = 20

    while i <= max_pages:
        print(f"正在获取第{i}页数据...")
        result = getpoi_page(cityname, keywords, i)

        try:
            result_json = json.loads(result)

            if result_json['status'] != '1':
                print(f"API返回错误: {result_json.get('info', '未知错误')}")
                break

            count = int(result_json.get('count', 0))
            if count == 0:
                print(f"关键字 '{keywords}' 在 '{cityname}' 中未找到更多数据")
                break

            pois = result_json.get('pois', [])
            if not pois:
                break

            for poi in pois:
                poilist.append(poi)

            total_count += len(pois)

            print(f"第{i}页获取到 {len(pois)} 条数据，累计 {total_count} 条")

            if count <= total_count:
                print(f"已获取所有数据，共 {total_count} 条")
                break

            i += 1
            time.sleep(0.1)

        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            print(f"原始返回: {result[:200]}...")
            break
        except Exception as e:
            print(f"处理数据时发生错误: {e}")
            break

    print(f"关键字 '{keywords}' 共获取到 {len(poilist)} 条数据")
    return poilist


def getpoi_page(cityname, keywords, page):
    """单页获取POI数据"""
    req_url = poi_search_url + "?key=" + amap_web_key + '&extensions=all&keywords=' + quote(
        keywords) + '&city=' + quote(cityname) + '&citylimit=true' + '&offset=25' + '&page=' + str(
        page) + '&output=json'

    try:
        req = request.Request(req_url)
        req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
        with request.urlopen(req, timeout=10) as f:
            data = f.read()
            return data.decode('utf-8')
    except Exception as e:
        print(f"请求失败: {e}")
        return '{"status":"0","info":"请求失败"}'


def save_to_csv(poilist, cityname, classfield):
    """数据写入CSV文件（使用Python标准库）"""
    if not poilist:
        print(f"没有数据可写入，跳过 {classfield}")
        return

    # 确保目录存在
    if not os.path.exists('data'):
        os.makedirs('data')

    # 保存CSV文件
    filename = f'data/poi-{cityname}-{classfield}.csv'

    with open(filename, 'w', newline='', encoding='utf-8-sig') as csvfile:
        # 定义CSV字段
        fieldnames = ['lon', 'lat', 'name', 'address', 'pname', 'cityname', 'adname', 'business_area', 'type', 'tel',
                      'id']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        # 写入表头
        writer.writeheader()

        # 写入数据
        for poi in poilist:
            location = poi.get('location', '')
            name = poi.get('name', '')
            address = poi.get('address', '')
            pname = poi.get('pname', '')
            cityname_poi = poi.get('cityname', '')
            adname = poi.get('adname', '')
            business_area = poi.get('business_area', '')
            type_str = poi.get('type', '')
            tel = poi.get('tel', '')
            poi_id = poi.get('id', '')

            # 处理坐标
            if location:
                try:
                    lng_str, lat_str = location.split(',')
                    lng = float(lng_str.strip())
                    lat = float(lat_str.strip())

                    # 坐标转换
                    if coord == 2:
                        lng, lat = gcj02_to_wgs84(lng, lat)
                    elif coord == 3:
                        lng, lat = gcj02_to_bd09(lng, lat)
                except:
                    lng, lat = '', ''
            else:
                lng, lat = '', ''

            # 写入行
            writer.writerow({
                'lon': lng,
                'lat': lat,
                'name': name,
                'address': address,
                'pname': pname,
                'cityname': cityname_poi,
                'adname': adname,
                'business_area': business_area,
                'type': type_str,
                'tel': tel,
                'id': poi_id
            })

    print(f"数据已保存到: {filename}")
    return filename


def get_data(city, keyword):
    """根据城市名以及POI类型爬取数据"""
    print(f"\n{'=' * 60}")
    print(f"开始爬取城市: {city}，关键字: {keyword}")
    print(f"{'=' * 60}")

    # 直接爬取整个城市
    all_pois = getpois(city, keyword)

    if not all_pois:
        print(f"未获取到 {city} 的 {keyword} 数据")
        return

    print(f"{city} 的 {keyword} 数据汇总，共 {len(all_pois)} 条")

    # 保存数据
    save_to_csv(all_pois, city, keyword)

    print(f"{city} 的 {keyword} 数据爬取完成")


# ========== 主程序 ==========
if __name__ == '__main__':
    print("武汉POI数据爬取程序（CSV版）")
    print("=" * 60)

    # 创建数据目录
    if not os.path.exists('data'):
        os.makedirs('data')
        print("创建数据目录: data")

    print(f"高德Key: {amap_web_key[:10]}...")
    print(f"爬取城市: {', '.join(city)}")
    print(f"爬取关键字: {', '.join(keyword)}")
    print(f"输出坐标系: {'GCJ02' if coord == 1 else 'WGS84' if coord == 2 else 'BD09'}")
    print(f"输出格式: CSV (.csv)")
    print("=" * 60)

    start_time = time.time()

    # 遍历所有城市和关键字
    for ct in city:
        for kw in keyword:
            try:
                get_data(ct, kw)
                print(f"等待3秒后继续下一个关键字...")
                time.sleep(3)
            except Exception as e:
                print(f"处理 {ct} 的 {kw} 时发生错误: {e}")
                continue

    end_time = time.time()
    elapsed_time = end_time - start_time

    print("\n" + "=" * 60)
    print("所有数据爬取完成")
    print(f"数据保存在 'data' 目录中")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    print("=" * 60)

    # 显示生成的文件
    if os.path.exists('data'):
        files = os.listdir('data')
        if files:
            print("生成的文件:")
            for file in files:
                file_path = os.path.join('data', file)
                file_size = os.path.getsize(file_path) / 1024  # KB
                print(f"  - {file} ({file_size:.2f} KB)")