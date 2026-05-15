import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import argparse
import os


def draw_cdf(input_csv, output_png, model_name):
    # 读取数据
    df = pd.read_csv(input_csv)

    # 确保 inactive_time 是数值类型
    df['inactive_time'] = pd.to_numeric(df['inactive_time'], errors='coerce')

    # 移除 inactive_time 中的 NaN 值和 inactive_time == 0 的行
    df = df.dropna(subset=['inactive_time'])
    df = df[df['inactive_time'] > 0]

    # 生成 CDF
    inactive_times = df['inactive_time'].sort_values()
    cdf = np.arange(1, len(inactive_times)+1) / len(inactive_times) * 100  # 转换为百分比

    # 画图
    plt.figure(figsize=(8, 6))
    plt.plot(cdf, inactive_times, lw=2, marker='o', color='blue')  # 使用圆点标记每个数据点
    plt.xscale('linear')  # 使用线性横轴
    plt.yscale('log')  # 纵轴为对数
    plt.xlabel('CDF (%)')
    plt.ylabel('Tensor Inactive Period Total (µs)')
    plt.title(f'Distribution of Tensor Inactive Period Total Lengths for {model_name} (Excluding Zero Inactive Time)')
    plt.grid(True, which='both', ls='--', alpha=0.5)
    plt.savefig(output_png, dpi=300, bbox_inches='tight')  # 保存图像
    plt.close()
    print(f"CDF plot saved to {output_png}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Draw tensor inactive period CDF plot.')
    parser.add_argument('--input', '-i', required=True, help='Input parsed CSV file path')
    parser.add_argument('--output', '-o', required=True, help='Output PNG image path')
    parser.add_argument('--model', '-m', required=True, help='Model name for plot title')
    args = parser.parse_args()

    draw_cdf(args.input, args.output, args.model)
