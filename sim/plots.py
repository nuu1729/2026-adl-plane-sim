# -*- coding: utf-8 -*-
"""シミュレーション結果の図(PNG)"""
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

C1 = '#257de0'      # 系列 1(青)
C2 = '#f47230'      # 系列 2(オレンジ)
INK = '#191919'
INK2 = '#666666'
GRID = '#e4e4e4'
PART = {'body': '#9aa7b4', 'wing': C1, 'h_tail': C2}

from matplotlib import font_manager  # noqa: E402
_HAVE = {f.name for f in font_manager.fontManager.ttflist}
_FONTS = [f for f in ('Yu Gothic', 'Meiryo', 'MS Gothic', 'Hiragino Sans', 'Noto Sans CJK JP') if f in _HAVE] + ['DejaVu Sans']

plt.rcParams.update({
    'font.family': _FONTS,
    'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
    'axes.titlelocation': 'left', 'lines.linewidth': 2, 'figure.dpi': 110, 'savefig.dpi': 150,
    'axes.unicode_minus': False,
})


def _body_xy(th, X, H, gl, scale):
    """機体の側面シルエット(胴体の線と主翼・尾翼の位置)を世界座標へ"""
    P = gl.P
    cg = gl.cg_mm
    pts = np.array([[P.NOSE_CX - P.NOSE_R, P.NOSE_CZ], [P.BODY_LEN, 0.0],
                    [P.BODY_LEN, P.FIN_H], [P.BODY_LEN - P.FIN_ROOT, 0]])
    out = []
    for bx, bz in pts:
        bx, bz = (bx - cg[0]) * 1e-3 * scale, (bz - cg[2]) * 1e-3 * scale
        c, s = math.cos(th), math.sin(th)
        out.append((X - bx * c - bz * s, H - bx * s + bz * c))
    return np.array(out)


def plot_trajectory(gl, res, out):
    t, X, H, th = res['t'], res['X'], res['H'], np.radians(res['theta'])
    on = res['rubber'] > 0.5
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(X, H, color=C1, label='重心の軌跡')
    ax.plot(X[on], H[on], color=C2, lw=3, label='ゴムで加速中')
    # 0.25 s ごとに機体の姿勢(5 倍に拡大した側面形)
    scale = 5.0
    for ti in np.arange(0, t[-1], 0.25):
        i = np.searchsorted(t, ti)
        p = _body_xy(th[i], X[i], H[i], gl, scale)
        ax.plot([p[0, 0], p[1, 0]], [p[0, 1], p[1, 1]], color=INK2, lw=1.2)
        ax.plot([p[1, 0], p[2, 0], p[3, 0]], [p[1, 1], p[2, 1], p[3, 1]], color=INK2, lw=1.0)
    s = res['summary']
    ia = int(np.argmax(H))
    ax.annotate('最高 %.1f m' % H[ia], (X[ia], H[ia]), xytext=(10, 6), textcoords='offset points', color=INK, fontsize=9)
    ax.annotate('着地 %.1f s' % t[-1], (X[-1], H[-1]), xytext=(6, 8), textcoords='offset points', color=INK, fontsize=9)
    if s['t_release']:
        ir = np.searchsorted(t, s['t_release'])
        ax.annotate('離脱 %.1f m/s' % s['v_release'], (X[ir], H[ir]), xytext=(-10, -18), textcoords='offset points',
                    color=INK, fontsize=9, ha='right')
    ax.axhline(0, color='#bbbbbb', lw=1)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('水平距離 [m]')
    ax.set_ylabel('高さ [m]')
    ax.set_title('発射から着地までの軌跡(ゴム %.0f mm 引き・発射角 %.0f°)' % (gl.P.PULL, gl.P.LAUNCH_ANGLE_DEG))
    ax.text(0.0, -0.16, '灰色の線は 0.25 s ごとの機体姿勢(5 倍に拡大)', transform=ax.transAxes, va='top',
            fontsize=8.5, color=INK2, ha='left')
    ax.legend(loc='upper right', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'trajectory.png'))
    plt.close(fig)


def plot_timeseries(gl, res, tr, out):
    t = res['t']
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    items = [('V', '速度 [m/s]', tr['V'] if tr else None, 'トリム速度'),
             ('theta', 'ピッチ姿勢 θ [°]', None, None),
             ('alpha', '迎角 α [°]', tr['alpha'] if tr else None, 'トリム迎角')]
    for ax, (k, lab, ref, reflab) in zip(axs, items):
        y = res[k].copy()
        if k == 'theta':
            y = (y + 180) % 360 - 180
        ax.plot(t, y, color=C1)
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=1, ls='--')
            ax.text(t[-1], ref, ' ' + reflab, va='bottom', ha='right', fontsize=8.5, color=INK2)
        ax.set_ylabel(lab)
        on = res['rubber'] > 0.5
        if on.any():
            ax.axvspan(t[0], t[on][-1], color=C2, alpha=0.15, lw=0)
    axs[0].set_title('時間変化(オレンジの帯 = ゴムで加速中)')
    axs[2].set_xlabel('時間 [s]')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'timeseries.png'))
    plt.close(fig)


def plot_aero(gl, tr, out):
    al = np.arange(-6, 18.1, 1.0)
    V = tr['V'] if tr else 7.0
    c = np.array([gl.coeffs(a, V=V) for a in al])
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].plot(al, c[:, 0], color=C1, marker='o', ms=3)
    axs[0].set_xlabel('迎角 α [°]')
    axs[0].set_title('揚力係数 CL')
    axs[1].plot(al, c[:, 2], color=C1, marker='o', ms=3)
    axs[1].axhline(0, color='#bbbbbb', lw=1)
    axs[1].set_xlabel('迎角 α [°]')
    axs[1].set_title('ピッチングモーメント Cm(重心まわり)')
    axs[2].plot(c[:, 1], c[:, 0], color=C1, marker='o', ms=3)
    axs[2].set_xlabel('抗力係数 CD')
    axs[2].set_title('極曲線 CL–CD')
    if tr:
        for ax, (x, y) in zip(axs, [(tr['alpha'], tr['CL']), (tr['alpha'], 0.0), (tr['CD'], tr['CL'])]):
            ax.plot([x], [y], 'o', color=C2, ms=8, mec='white', mew=2, zorder=5)
            ax.annotate('トリム', (x, y), xytext=(8, -12), textcoords='offset points', fontsize=9, color=INK)
    fig.suptitle('組立機体の空力特性(VLM、%.1f m/s)' % V, x=0.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'aero.png'))
    plt.close(fig)


def plot_geometry(gl, out):
    P, geo = gl.P, gl.geo
    fig = plt.figure(figsize=(11, 7.5))
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)
    # 側面図: 胴体の足し引き手順をそのまま描く
    for op, shape, y0, y1, name in geo.body_ops():
        fc = PART['body'] if op == 'add' else 'white'
        if shape[0] == 'circle':
            ax1.add_patch(Circle((shape[1], shape[2]), shape[3], fc=fc, ec='none', zorder=2 if op == 'add' else 3))
        else:
            ax1.add_patch(Polygon(shape[1], closed=True, fc=fc, ec='none', zorder=2 if op == 'add' else 3))
    for s, col in zip(gl.surfaces, (PART['wing'], PART['h_tail'])):
        g = s.grid * 1e3
        j = g.shape[1] // 2
        ax1.plot(g[:, j, 0], g[:, j, 2], color=col, lw=2.5, zorder=4)
        ax2.plot(g[:, :, 0].T, g[:, :, 1].T, color=col, lw=0.4, alpha=0.6)
        ax2.plot(g[:, :, 0], g[:, :, 1], color=col, lw=0.4, alpha=0.6)
    hk = gl.hook_point_mm()
    cg, npx = gl.cg_mm, gl.np_x * 1e3
    for ax in (ax1, ax2):
        yv = cg[2] if ax is ax1 else 0
        ax.plot([cg[0]], [yv], 'o', ms=9, color=INK, mec='white', mew=2, zorder=6)
        ax.annotate('重心', (cg[0], yv), xytext=(0, -16) if ax is ax1 else (-14, -16), textcoords='offset points',
                    ha='center' if ax is ax1 else 'right', fontsize=9, color=INK)
        ax.plot([npx], [yv], 'D', ms=7, color=C2, mec='white', mew=1.5, zorder=6)
        ax.annotate('中立点', (npx, yv), xytext=(14, 10), textcoords='offset points', ha='left', fontsize=9, color=INK)
    ax1.plot([hk[0]], [hk[2]], 'v', ms=8, color=INK2, zorder=6)
    ax1.annotate('フック', (hk[0], hk[2]), xytext=(0, -16), textcoords='offset points', ha='center', fontsize=9, color=INK)
    ax1.plot([P.NOSE_CX], [P.NOSE_CZ], marker='o', ms=4, color=INK2, zorder=6)
    ax1.annotate('おもり %.1f g' % gl.ballast_g, (P.NOSE_CX, P.NOSE_CZ), xytext=(0, 18), textcoords='offset points',
                 ha='center', fontsize=9, color=INK)
    ax1.set_aspect('equal')
    ax1.set_xlim(-5, P.BODY_LEN + 5)
    ax1.set_ylim(-25, P.FIN_H + 8)
    ax1.set_title('側面(灰 = body、青 = 主翼の中央断面、橙 = 水平尾翼)')
    ax1.set_xlabel('X [mm]')
    ax1.set_ylabel('Z [mm]')
    ax2.plot([0, P.BODY_LEN], [0, 0], color=PART['body'], lw=3)
    ax2.set_aspect('equal')
    ax2.set_title('上面(渦格子のパネル)')
    ax2.set_xlabel('X [mm]')
    ax2.set_ylabel('Y [mm]')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'geometry.png'))
    plt.close(fig)


def plot_sweep(pulls, angles, T, D, out, mark=None):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, Z, title, unit in ((axs[0], T, '飛行時間', 's'), (axs[1], D, '水平距離', 'm')):
        im = ax.imshow(Z, origin='lower', cmap='Blues', aspect='auto')
        for i, p in enumerate(pulls):
            for j, a in enumerate(angles):
                v = Z[i, j]
                ax.text(j, i, '%.1f' % v, ha='center', va='center', fontsize=8,
                        color='white' if v > 0.6 * np.nanmax(Z) else INK)
        if mark:
            ax.plot([list(angles).index(mark[1])], [list(pulls).index(mark[0])], 's', ms=22, mfc='none', mec=C2, mew=2)
        ax.set_xticks(range(len(angles)), [str(a) for a in angles])
        ax.set_yticks(range(len(pulls)), [str(p) for p in pulls])
        ax.grid(False)
        ax.set_xlabel('発射角 [°]')
        ax.set_ylabel('ゴムの引き量 [mm]')
        ax.set_title('%s [%s]' % (title, unit))
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle('発射条件ごとの結果(橙の枠 = 今回の条件)', x=0.01, ha='left', fontsize=12, fontweight='bold', color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'sweep.png'))
    plt.close(fig)


def make_all(gl, tr, res, out):
    os.makedirs(out, exist_ok=True)
    plot_trajectory(gl, res, out)
    plot_timeseries(gl, res, tr, out)
    plot_aero(gl, tr, out)
    plot_geometry(gl, out)
