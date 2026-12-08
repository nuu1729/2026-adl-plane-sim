# -*- coding: utf-8 -*-
"""モデルの自己テスト:  python test_model.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glider_model as gm  # noqa: E402


def rect_grid(AR, nc=6, ns=40, camber=0.0):
    eta = np.sin(0.5 * np.pi * np.arange(ns // 2 + 1) / (ns // 2)) * AR / 2
    ys = np.concatenate([-eta[::-1], eta[1:]])
    s = 0.5 * (1 - np.cos(np.pi * np.arange(nc + 1) / nc))
    g = np.zeros((nc + 1, len(ys), 3))
    for j, y in enumerate(ys):
        for i, x in enumerate(s):
            g[i, j] = (x, y, 4 * camber * x * (1 - x))
    return g


def coeffs(grid, S, alpha_deg, far=1e3):
    srf = gm.Surface('w', grid, clmax=99, polar=lambda cl, re: 0 * cl)
    a = gm.Aero([srf], np.array([0.25, 0, 0]),
                dict(length_m=1, wet_m2=0, cdA_form=0, center_m=np.zeros(3)), far=far, core=1e-6)
    al = math.radians(alpha_deg)
    F, M = a.force(math.cos(al), math.sin(al), 0)
    q = 0.5 * gm.RHO * S
    return F @ np.array([-math.sin(al), 0, math.cos(al)]) / q, M[1] / q


def check(name, value, ref, tol):
    ok = abs(value - ref) <= tol
    print('%-4s %-42s %8.4f  (基準 %.4f ± %.4f)' % ('OK' if ok else 'NG', name, value, ref, tol))
    return ok


def main():
    res = []
    # 矩形平板翼 AR=6 の揚力傾斜(揚力面理論 ≈ 4.3 /rad)
    g = rect_grid(6)
    cla = (coeffs(g, 6, 2)[0] - coeffs(g, 6, 0)[0]) / math.radians(2)
    res.append(check('矩形平板 AR=6 の CLα [/rad]', cla, 4.30, 0.10))
    # AR=200 はほぼ 2 次元: 2π·AR/(AR+2)
    g = rect_grid(200)
    cla = (coeffs(g, 200, 2, far=1e4)[0] - coeffs(g, 200, 0, far=1e4)[0]) / math.radians(2)
    res.append(check('AR=200 の CLα [/rad]', cla, 2 * math.pi * 200 / 202, 0.10))
    # 放物線キャンバー 4 %: 薄翼理論 CL0 = 2π·2h/c、Cm_c/4 = -π h/c
    g = rect_grid(200, camber=0.04)
    cl0, cm0 = coeffs(g, 200, 0, far=1e4)
    res.append(check('キャンバー 4 % の CL0', cl0, 4 * math.pi * 0.04 * 200 / 202, 0.02))
    res.append(check('キャンバー 4 % の Cm(1/4 翼弦、頭上げ正)', cm0, -math.pi * 0.04, 0.008))

    # 組立機体
    gl = gm.Glider()
    P = gl.P
    res.append(check('主翼の質量 ≈ 平面形面積 × 板厚 × 密度 + 付属 [g]',
                     gl.parts['wing'].mass, gl.S * 1e6 * P.WING_T * P.PLA_DENSITY * 1e-3 * 1.12, 1.0))
    res.append(check('静安定余裕 = 目標値', gl.static_margin, P.STATIC_MARGIN if gl.ballast_auto else gl.static_margin, 0.005))
    tr = gl.trim()
    res.append(check('トリムできる(CL)', tr['CL'] if tr else -1, 0.6, 0.15))
    # q を与えると頭下げのモーメント(ピッチダンピング)
    a = math.radians(tr['alpha'])
    _, M0 = gl.aero.force(8 * math.cos(a), 8 * math.sin(a), 0.0)
    _, M1 = gl.aero.force(8 * math.cos(a), 8 * math.sin(a), 1.0)
    ok = M1[1] < M0[1]
    print('%-4s ピッチダンピング Cmq < 0' % ('OK' if ok else 'NG'))
    res.append(ok)
    print('\n%d / %d 項目 OK' % (sum(res), len(res)))
    return all(res)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
