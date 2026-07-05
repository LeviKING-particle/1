import os
import pandas as pd


def convert_csv_to_excel():
    """将data目录中的所有CSV文件转换为Excel文件"""

    # 检查data目录是否存在
    if not os.path.exists('data'):
        print("data目录不存在！")
        return

    # 获取所有CSV文件
    csv_files = [f for f in os.listdir('data') if f.endswith('.csv')]

    if not csv_files:
        print("没有找到CSV文件！")
        return

    print(f"找到 {len(csv_files)} 个CSV文件，开始转换...")

    success_count = 0
    for csv_file in csv_files:
        try:
            # 构建完整路径
            csv_path = os.path.join('data', csv_file)
            xlsx_path = os.path.join('data', csv_file.replace('.csv', '.xlsx'))

            # 读取CSV文件
            df = pd.read_csv(csv_path, encoding='utf-8-sig')

            # 保存为Excel文件
            df.to_excel(xlsx_path, index=False, engine='openpyxl')

            print(f"✓ 转换成功: {csv_file} → {csv_file.replace('.csv', '.xlsx')}")
            success_count += 1

        except Exception as e:
            print(f"✗ 转换失败 {csv_file}: {e}")

    print(f"\n转换完成！成功 {success_count}/{len(csv_files)} 个文件")


if __name__ == '__main__':
    convert_csv_to_excel()