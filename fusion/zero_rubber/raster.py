# -*- coding: utf-8 -*-
"""
Z バッファ方式の簡易レンダラ(平行投影、陰影 + 輪郭線)。matplotlib の面ソートより隠面が正確。

    img = render_view(meshes, elev, azim, size=900)
        meshes : [(tri (N,3,3) ndarray, rgb (3,) 0..1, part_id int)]
        戻り値 : (H, W, 3) float 画像
"""
import math

import numpy as np


def _view_basis(elev, azim):
    """matplotlib の view_init と同じ向き(azim: Z 軸まわり、elev: 仰角)。
    戻り値: 右方向 r、上方向 u、視線(画面の奥へ)d"""
    e, a = math.radians(elev), math.radians(azim)
    eye = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])  # 視点の方向
    d = -eye
    up0 = np.array([0, 0, 1.0]) if abs(eye[2]) < 0.99 else np.array([-math.cos(a), -math.sin(a), 0.0])
    r = np.cross(d, up0)
    r /= np.linalg.norm(r)
    u = np.cross(r, d)
    return r, u, d


def render_view(meshes, elev, azim, size=900, margin=0.04, bounds=None, light=(-0.35, -0.55, 0.75)):
    r, u, d = _view_basis(elev, azim)
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    allp = np.vstack([m[0].reshape(-1, 3) for m in meshes])
    if bounds is None:
        X = allp @ r
        Y = allp @ u
        x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
    else:
        x0, x1, y0, y1 = bounds
    span = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W = H = size
    s = size / span
    zbuf = np.full((H, W), np.inf)
    cbuf = np.ones((H, W, 3))
    ibuf = np.full((H, W), -1, np.int32)
    for tri, rgb, pid in meshes:
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-12
        tri, n = tri[ok], n[ok] / ln[ok][:, None]
        shade = 0.35 + 0.65 * np.abs(n @ L) ** 0.9
        cols = np.clip(np.asarray(rgb)[None, :] * shade[:, None], 0, 1)
        px = (tri @ r - cx) * s + W / 2
        py = H / 2 - (tri @ u - cy) * s
        pz = tri @ d
        xmin = np.floor(px.min(1)).astype(int)
        xmax = np.ceil(px.max(1)).astype(int)
        ymin = np.floor(py.min(1)).astype(int)
        ymax = np.ceil(py.max(1)).astype(int)
        # 1 画素未満の三角形は重心の画素へまとめて書く(高速化)
        small = ((xmax - xmin) <= 1) & ((ymax - ymin) <= 1)
        if small.any():
            ix = np.clip(px[small].mean(1).astype(int), 0, W - 1)
            iy = np.clip(py[small].mean(1).astype(int), 0, H - 1)
            iz = pz[small].mean(1)
            order = np.argsort(-iz)          # 奥から書けば手前が残る
            ix, iy, iz, cc = ix[order], iy[order], iz[order], cols[small][order]
            closer = iz < zbuf[iy, ix]
            zbuf[iy[closer], ix[closer]] = iz[closer]
            cbuf[iy[closer], ix[closer]] = cc[closer]
            ibuf[iy[closer], ix[closer]] = pid
        for k in np.nonzero(~small)[0]:
            xa, xb = max(xmin[k], 0), min(xmax[k], W - 1)
            ya, yb = max(ymin[k], 0), min(ymax[k], H - 1)
            if xa > xb or ya > yb:
                continue
            gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            (x_0, x_1, x_2), (y_0, y_1, y_2) = px[k], py[k]
            den = (y_1 - y_2) * (x_0 - x_2) + (x_2 - x_1) * (y_0 - y_2)
            if abs(den) < 1e-12:
                continue
            w0 = ((y_1 - y_2) * (gx - x_2) + (x_2 - x_1) * (gy - y_2)) / den
            w1 = ((y_2 - y_0) * (gx - x_2) + (x_0 - x_2) * (gy - y_2)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not inside.any():
                continue
            z = w0 * pz[k, 0] + w1 * pz[k, 1] + w2 * pz[k, 2]
            sub = zbuf[ya:yb + 1, xa:xb + 1]
            m = inside & (z < sub)
            if m.any():
                sub[m] = z[m]
                cbuf[ya:yb + 1, xa:xb + 1][m] = cols[k]
                ibuf[ya:yb + 1, xa:xb + 1][m] = pid
    # 輪郭線: 部品の境目と奥行きの段差
    edge = np.zeros((H, W), bool)
    zf = np.where(np.isinf(zbuf), 1e9, zbuf)
    tol = 1.2 / s * 2.5
    for dy, dx in ((0, 1), (1, 0)):
        a_id, b_id = ibuf[:H - dy, :W - dx], ibuf[dy:, dx:]
        a_z, b_z = zf[:H - dy, :W - dx], zf[dy:, dx:]
        e = (a_id != b_id) | (np.abs(a_z - b_z) > tol)
        edge[:H - dy, :W - dx] |= e
    cbuf[edge] = cbuf[edge] * 0.35
    return cbuf
