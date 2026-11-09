import os
import numpy as np
from os.path import join
from collections import defaultdict
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from scipy.interpolate import PchipInterpolator
import argparse

def make_parser():
    """创建离线轨迹后处理参数解析器。
    输入：无；输出：ArgumentParser，含 --loadpath/--savepath 两个目录。
    """
    parser = argparse.ArgumentParser("GSI")
    parser.add_argument("--loadpath", type=str, default=".\\YOLOX_outputs\\yolox_x_mix_det\\run033\\track_results")
    parser.add_argument("--savepath", type=str, default=".\\YOLOX_outputs\\yolox_x_mix_det\\run033\\track_results_gsi")
    return parser

def LinearInterpolation(input_, interval):
    """按 ID 与帧号排序，并为短缺口补线性插值行。
    输入：input_=[R,10] MOT 数组、interval 最大端点帧差的严格上限；
    输出：[R+K,10] 数组；默认 interval=20 时仅填充端点差 2..19 的缺口。
    """
    input_ = input_[np.lexsort([input_[:, 0], input_[:, 1]])]  
    output_ = input_.copy()

    id_pre, f_pre, row_pre = -1, -1, np.zeros((10,))
    for row in input_:
        f_curr, id_curr = row[:2].astype(int)
        if id_curr == id_pre:  
            if f_pre + 1 < f_curr < f_pre + interval:
                for i, f in enumerate(range(f_pre + 1, f_curr), start=1):  
                    step = (row - row_pre) / (f_curr - f_pre) * i
                    row_new = row_pre + step
                    output_ = np.append(output_, row_new[np.newaxis, :], axis=0)
        else:  
            id_pre = id_curr
        row_pre = row
        f_pre = f_curr
    output_ = output_[np.lexsort([output_[:, 0], output_[:, 1]])]
    return output_


def GaussianSmooth(input_, tau):
    """备用的逐坐标高斯过程轨迹拟合。
    输入：input_=[R,10]、tau 核长度尺度参数；输出：十列轨迹行列表。
    不足两行或拟合异常的 ID 会被跳过。当前 GSInterpolation 不调用此函数。
    """
    output_ = []
    ids = set(input_[:, 1])
    for id_ in ids:
        tracks = input_[input_[:, 1] == id_]

        if len(tracks) < 2:
            continue

        len_scale = np.clip(tau * np.log(tau ** 3 / len(tracks)), tau ** -1, tau ** 2)
        if not np.isfinite(len_scale) or len_scale <= 0:
            len_scale = 1.0

        kernel = RBF(len_scale)

        t = tracks[:, 0].reshape(-1, 1)
        x = tracks[:, 2].reshape(-1, 1)
        y = tracks[:, 3].reshape(-1, 1)
        w = tracks[:, 4].reshape(-1, 1)
        h = tracks[:, 5].reshape(-1, 1)

        try:
            # Use one GPR per feature
            xx = GPR(kernel).fit(t, x).predict(t)
            yy = GPR(kernel).fit(t, y).predict(t)
            ww = GPR(kernel).fit(t, w).predict(t)
            hh = GPR(kernel).fit(t, h).predict(t)
        except Exception as e:
            print(f"GPR error for ID {id_}: {e}")
            continue

        output_.extend([
            [t[i, 0], id_, xx[i, 0], yy[i, 0], ww[i, 0], hh[i, 0], 1, -1, -1, -1]
            for i in range(len(t))
        ])

    return output_

def smooth_track_1d(t, values):
    """构建一维 PCHIP，并在原时间点求值。
    输入：t 和 values 各为 [L] 或 [L,1]，时间严格递增；输出：[L] 数组。
    在原节点求值通常复现原值，不能据函数名宣称执行了高斯平滑。
    """
    interp = PchipInterpolator(t.flatten(), values.flatten())
    return interp(t.flatten())

def GaussianSmooth_1D(input_):
    """按轨迹 ID 对四个框坐标调用 PCHIP 节点求值。
    输入：input_=[R,10]；输出：十列行列表，分数写 1、后三列写 -1。
    只有一行的 ID 被丢弃；该函数虽命名 GaussianSmooth，但不使用高斯过程。
    """
    output_ = []
    ids = set(input_[:, 1])
    for id_ in ids:
        tracks = input_[input_[:, 1] == id_]
        if len(tracks) < 2:
            continue

        t = tracks[:, 0].reshape(-1, 1)
        x = tracks[:, 2].reshape(-1, 1)
        y = tracks[:, 3].reshape(-1, 1)
        w = tracks[:, 4].reshape(-1, 1)
        h = tracks[:, 5].reshape(-1, 1)

        try:
            xx = smooth_track_1d(t, x)
            yy = smooth_track_1d(t, y)
            ww = smooth_track_1d(t, w)
            hh = smooth_track_1d(t, h)
        except Exception as e:
            print(f"[Smooth error] ID {id_}: {e}")
            continue

        output_.extend([
            [t[i, 0], id_, xx[i], yy[i], ww[i], hh[i], 1, -1, -1, -1]
            for i in range(len(t))
        ])

    return output_
# GSI
def GSInterpolation(path_in, path_out, interval, tau):
    """从单序列轨迹文件读取、补帧并输出离线结果。
    输入：path_in/path_out、interval、兼容参数 tau；输出：None，写十列 MOT 文本。
    实际路径是 LinearInterpolation -> GaussianSmooth_1D（PCHIP），tau 未使用。
    np.loadtxt 要求可索引的二维多行输入；目录批处理会捕获异常后继续。
    """
    input_ = np.loadtxt(path_in, delimiter=',')
    li = LinearInterpolation(input_, interval)
    # 实际使用 PCHIP 节点求值；并未调用上面的高斯过程 GaussianSmooth。
    gsi = GaussianSmooth_1D(li)
    np.savetxt(path_out, gsi, fmt='%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d')
    
if __name__ == '__main__':
    args = make_parser().parse_args()
    numfiles = len (os.listdir(args.loadpath))
    for index, txtfile in enumerate(os.listdir(args.loadpath)):
        loadtxtpath = os.path.join(args.loadpath, txtfile)
        savetxtpath = os.path.join(args.savepath, txtfile)
        print('Progress: {}/{}. Fetching {} \n'.format(index, numfiles, txtfile))
        try:
            GSInterpolation(
                path_in=loadtxtpath,
                path_out=savetxtpath,
                interval=20,
                tau=10
            )
        except Exception as e:
            print(f"Error processing {txtfile}: {e}")
