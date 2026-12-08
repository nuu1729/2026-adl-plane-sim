# -*- coding: utf-8 -*-
"""
組み立てた 3 パーツ(body / wing / h_tail)の質量特性と空力モデル

    形状は fusion/rubber_glider/glider_params.py と glider_geom.py から読む(CAD と同じ定義)。

空力モデル
    - 渦格子法(VLM): 主翼(円弧キャンバー面・上反角・翼端丸め)と水平尾翼を同時に解く。
      主翼の吹き下ろしが尾翼に及ぼす影響・ピッチ角速度 q の効果も含む。
    - 翼素ごとの補正: 断面揚力係数が cl_max を超えた翼素は循環を頭打ちにする(失速)。
      局所迎角 20〜35° で平板の垂直力モデル(cn = 1.2 sin α)へ滑らかに切り替える(失速後・宙返り用)。
      形状抗力は低レイノルズ数の薄板の経験式。
    - 胴体: 板の摩擦抗力(層流平板)+ 機首・フックの形状抗力。揚力は無視。
    単位は SI(m, kg, s)。CAD 由来の mm / g はここで換算する。
"""
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAD_DIR = os.path.join(HERE, '..', 'fusion', 'rubber_glider')

RHO = 1.204          # 空気密度 kg/m^3(20 ℃)
NU = 1.51e-5         # 動粘性係数 m^2/s
G = 9.80665


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_params(path=None):
    return load_module('glider_params', path or os.path.join(CAD_DIR, 'glider_params.py'))


def load_geom(P):
    gm = load_module('glider_geom', os.path.join(CAD_DIR, 'glider_geom.py'))
    return gm, gm.Geom(P)


# =====================================================================
#  質量特性
# =====================================================================
class MassItem:
    """点群で表した質量(位置 mm、質量 g)"""

    def __init__(self, name, pts, m):
        self.name = name
        self.pts = np.asarray(pts, float).reshape(-1, 3)
        self.m = np.asarray(m, float).reshape(-1)

    @property
    def mass(self):
        return float(self.m.sum())

    @property
    def cg(self):
        return (self.pts * self.m[:, None]).sum(0) / self.mass

    def iyy_about(self, c):
        d = self.pts - c
        return float((self.m * (d[:, 0] ** 2 + d[:, 2] ** 2)).sum())

    def scaled_to(self, mass, cg):
        """Fusion が出した質量・重心に合わせる(分布の形は保ったまま平行移動・比例)"""
        k = mass / self.mass
        return MassItem(self.name, self.pts + (np.asarray(cg) - self.cg), self.m * k)


def _inside_shape(shape, X, Z, gm):
    if shape[0] == 'circle':
        _, cx, cz, r = shape
        return (X - cx) ** 2 + (Z - cz) ** 2 <= r * r
    pts = gm.poly_ccw(shape[1])
    m = np.ones_like(X, bool)
    for i in range(len(pts)):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % len(pts)]
        m &= (x1 - x0) * (Z - z0) - (z1 - z0) * (X - x0) >= 0
    return m


def body_mass(P, geo, gm, h=0.25, hy=0.2):
    """胴体の足し引き手順をボクセル化して質量分布を出す"""
    ops = geo.body_ops()
    xmin = P.NOSE_CX - P.NOSE_R - 1
    xmax = P.BODY_LEN + 1
    zmin = min(geo.boom_bottom(P.HOOK_X) - P.HOOK_DROP, P.NOSE_CZ - P.NOSE_R) - 1
    zmax = max(P.FIN_H, P.WING_Z) + 1
    xs = np.arange(xmin, xmax, h) + h / 2
    zs = np.arange(zmin, zmax, h) + h / 2
    ys = np.arange(-P.BODY_T / 2, P.BODY_T / 2, hy) + hy / 2
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    occ = np.zeros((len(xs), len(zs), len(ys)), bool)
    for op, shape, y0, y1, _ in ops:
        m2 = _inside_shape(shape, X, Z, gm)
        ym = (ys >= y0) & (ys <= y1)
        m3 = m2[:, :, None] & ym[None, None, :]
        if op == 'add':
            occ |= m3
        else:
            occ &= ~m3
    ii, kk, jj = np.nonzero(occ)
    pts = np.stack([xs[ii], ys[jj], zs[kk]], 1)
    dm = P.PLA_DENSITY * h * h * hy * 1e-3                    # g(mm^3 → cm^3)
    side_area = (occ.any(2)).sum() * h * h                    # 側面積 mm^2(摩擦抗力用)
    item = MassItem('body', pts, np.full(len(pts), dm))
    return item, side_area


def wing_mass(P, geo, n=120):
    c, b, t = P.WING_CHORD, P.WING_SPAN, P.WING_T
    rho = P.PLA_DENSITY * 1e-3                                # g/mm^3
    pts, ms = [], []
    # 翼面(円弧の薄板)
    ys = (np.arange(n * 2) + 0.5) / (n * 2) * b - b / 2
    dy = b / (n * 2)
    for y in ys:
        xle = geo.planform_le(y, b, P.WING_TIP_R)
        xs = xle + (np.arange(40) + 0.5) / 40 * (c - xle)
        dx = (c - xle) / 40
        for x in xs:
            z = geo.camber_z(x)
            slope = 0.0 if geo.ARC_R is None else (c / 2 - x) / math.sqrt(geo.ARC_R ** 2 - (x - c / 2) ** 2)
            pts.append(geo.wing_to_asm(*geo.wing_local_dihedral(x, y, z)))
            ms.append(rho * t * dx * dy * math.sqrt(1 + slope * slope))
    # リブ(翼弦線から下面まで)
    sw = P.BODY_T + P.FIT_CLEARANCE + 2 * P.SADDLE_WALL
    k = 1
    xs = np.linspace(1.5, c - 1.5, 60)
    dx = xs[1] - xs[0]
    while k * P.WING_RIB_PITCH + P.WING_RIB_T / 2 <= b / 2 - P.WING_TIP_R:
        y = k * P.WING_RIB_PITCH
        if y - P.WING_RIB_T / 2 > sw / 2:
            for s in (1, -1):
                for x in xs:
                    hz = geo.camber_z(x) - t / 2
                    if hz > 0:
                        pts.append(geo.wing_to_asm(*geo.wing_local_dihedral(x, s * y, hz / 2)))
                        ms.append(rho * P.WING_RIB_T * hz * dx)
        k += 1
    # 中央サドル(側壁 2 枚 + 溝の天井より上の埋め)+ 横桟
    gw = P.BODY_T + P.FIT_CLEARANCE
    xs = np.linspace(0.5, c - 0.5, 80)
    dx = xs[1] - xs[0]
    for x in xs:
        top = geo.camber_z(x) - t / 2
        hw = top + P.SADDLE_DEPTH
        for yy in (-(gw + P.SADDLE_WALL) / 2, (gw + P.SADDLE_WALL) / 2):
            pts.append(geo.wing_to_asm(x, yy, top - hw / 2))
            ms.append(rho * P.SADDLE_WALL * hw * dx)
        if top > 0:
            pts.append(geo.wing_to_asm(x, 0, top / 2))
            ms.append(rho * gw * top * dx)
    xc = P.CROSSBAR_POS * c
    pts.append(geo.wing_to_asm(xc, 0, -P.CROSSBAR_H / 2))
    ms.append(rho * gw * P.CROSSBAR_LEN * P.CROSSBAR_H)
    return MassItem('wing', pts, ms)


def tail_mass(P, geo, n=60):
    c, b, t = P.HT_CHORD, P.HT_SPAN, P.HT_T
    rho = P.PLA_DENSITY * 1e-3
    pts, ms = [], []
    dy = b / n
    for y in (np.arange(n) + 0.5) * dy - b / 2:
        xle = geo.planform_le(y, b, P.HT_TIP_R)
        dx = (c - xle) / 20
        for x in xle + (np.arange(20) + 0.5) * dx:
            pts.append(geo.tail_to_asm(x, y, 0.0))
            ms.append(rho * t * dx * dy)
    return MassItem('h_tail', pts, ms)


# =====================================================================
#  渦格子法(VLM)
# =====================================================================
def _seg_vel(P, A, B, core):
    """線分渦 A→B(循環 1)が点 P に誘起する速度。P:(M,3) A,B:(N,3) → (M,N,3)"""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = (cr ** 2).sum(-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    L2 = (r0 ** 2).sum(-1)
    ok = (cr2 > (core ** 2) * L2) & (n1 > core) & (n2 > core)
    k = np.where(ok, ((r0 * (r1 / np.maximum(n1, 1e-12)[..., None]
                              - r2 / np.maximum(n2, 1e-12)[..., None])).sum(-1))
                 / (4 * np.pi * np.where(ok, cr2, 1.0)), 0.0)
    return cr * k[..., None]


def _horseshoe_vel(P, A, B, far, core):
    Af = A + np.array([far, 0, 0])
    Bf = B + np.array([far, 0, 0])
    return _seg_vel(P, Af, A, core) + _seg_vel(P, A, B, core) + _seg_vel(P, B, Bf, core)


def _chord_tangent(g, i, j, frac):
    """格子の翼弦方向の線(スパン方向は j と j+1 の平均)の、パネル i 内 frac 位置での接線。
    近くの 3 節点を通る 2 次曲線(弧長パラメータ)を微分する"""
    nc = g.shape[0] - 1
    line = 0.5 * (g[:, j] + g[:, j + 1])
    k0 = min(max(i - 1 if frac < 0.5 else i, 0), nc - 2) if nc >= 2 else 0
    if nc < 2:
        return line[1] - line[0]
    pts = line[k0:k0 + 3]
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    ti = t[i - k0] + frac * (t[i - k0 + 1] - t[i - k0])
    t0, t1, t2 = t
    d0 = (2 * ti - t1 - t2) / ((t0 - t1) * (t0 - t2))
    d1 = (2 * ti - t0 - t2) / ((t1 - t0) * (t1 - t2))
    d2 = (2 * ti - t0 - t1) / ((t2 - t0) * (t2 - t1))
    return d0 * pts[0] + d1 * pts[1] + d2 * pts[2]


class Surface:
    """揚力面 1 枚分の格子(座標は m)"""

    def __init__(self, name, grid, clmax, polar):
        self.name = name
        self.grid = grid                 # (nc+1, ns+1, 3)
        self.clmax = clmax
        self.polar = polar


def _cos_spacing(n):
    return 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))


def _span_stations(nh):
    """半翼のスパン方向の格子点(0..1)。翼端側を細かくするが、正弦間隔だけだと翼端のパネルが
    極端に細くなり、翼端の丸め(前縁の大きな後退)と重なって渦どうしが近づきすぎ、
    誘導速度が発散する。等間隔と半々に混ぜて最小幅を確保する"""
    u = np.arange(nh + 1) / nh
    return 0.5 * np.sin(0.5 * np.pi * u) + 0.5 * u


def wing_grid(P, geo, nc=6, nh=20):
    c, b = P.WING_CHORD, P.WING_SPAN
    eta = _span_stations(nh) * b / 2
    ys = np.concatenate([-eta[::-1], eta[1:]])
    s = _cos_spacing(nc)
    grid = np.zeros((nc + 1, len(ys), 3))
    for j, y in enumerate(ys):
        xle = geo.planform_le(y, b, P.WING_TIP_R)
        for i, si in enumerate(s):
            x = xle + si * (c - xle)
            grid[i, j] = geo.wing_to_asm(*geo.wing_local_dihedral(x, y, geo.camber_z(x)))
    return grid * 1e-3


def tail_grid(P, geo, nc=4, nh=8):
    c, b = P.HT_CHORD, P.HT_SPAN
    eta = _span_stations(nh) * b / 2
    ys = np.concatenate([-eta[::-1], eta[1:]])
    s = _cos_spacing(nc)
    grid = np.zeros((nc + 1, len(ys), 3))
    for j, y in enumerate(ys):
        xle = geo.planform_le(y, b, P.HT_TIP_R)
        for i, si in enumerate(s):
            grid[i, j] = geo.tail_to_asm(xle + si * (c - xle), y, 0.0)
    return grid * 1e-3


# 低レイノルズ数の断面特性(経験的な近似)
def make_cambered_plate_polar(camber):
    """円弧キャンバー薄板(Re 2万〜10万)。抗力最小の cl はキャンバーにほぼ比例
    (4 % で 0.55 前後)、最大揚力も 0 % の 0.75 から 4 % の 1.1 へ増える"""
    cl_opt = 13.7 * camber

    def polar(cl, re):
        cd0 = np.clip(0.020 * np.sqrt(6e4 / np.maximum(re, 1e3)), 0.012, 0.08)
        return cd0 + 0.035 * (cl - cl_opt) ** 2
    return polar, 0.75 + 8.75 * camber


def polar_cambered_plate(cl, re):
    """4 % の円弧キャンバー薄板(互換用)"""
    return make_cambered_plate_polar(0.04)[0](cl, re)


def polar_flat_plate(cl, re):
    cd0 = np.clip(0.018 * np.sqrt(6e4 / np.maximum(re, 1e3)), 0.010, 0.08)
    return cd0 + 0.06 * cl ** 2


class Aero:
    """組立形状の空力。force(ux, uz, q) が機体軸の力・モーメントを返す。
    機体軸: x 後ろ, z 上(CAD と同じ)。(ux, uz) は機体から見た空気の速度。"""

    def __init__(self, surfaces, cg_m, body_info, far=30.0, core=5e-4):
        self.surfaces = surfaces
        self.cg = np.asarray(cg_m, float)
        self.body = body_info
        A, B, CP, N, AREA, STRIP, CH, CEN = [], [], [], [], [], [], [], []
        self.strip_surface = []
        sid = 0
        for si, s in enumerate(surfaces):
            g = s.grid
            nc, ns = g.shape[0] - 1, g.shape[1] - 1
            for j in range(ns):
                chord = np.linalg.norm(g[-1, j] - g[0, j]) * 0.5 + np.linalg.norm(g[-1, j + 1] - g[0, j + 1]) * 0.5
                for i in range(nc):
                    p00, p10, p01, p11 = g[i, j], g[i + 1, j], g[i, j + 1], g[i + 1, j + 1]
                    A.append(p00 + 0.25 * (p10 - p00))
                    B.append(p01 + 0.25 * (p11 - p01))
                    a3 = p00 + 0.75 * (p10 - p00)
                    b3 = p01 + 0.75 * (p11 - p01)
                    CP.append(0.5 * (a3 + b3))
                    # 法線は制御点(3/4 点)での接線から作る(パネルの対角線から作ると中点の勾配になり、
                    # キャンバーの効果が弱く出る)
                    T = _chord_tangent(g, i, j, 0.75)
                    Sv = 0.5 * ((p01 - p00) + (p11 - p10))
                    n = np.cross(T, Sv)
                    if n[2] < 0:
                        n = -n
                    AREA.append(0.5 * np.linalg.norm(np.cross(p11 - p00, p01 - p10)))
                    CEN.append(0.25 * (p00 + p10 + p01 + p11))
                    N.append(n / np.linalg.norm(n))
                    STRIP.append(sid)
                CH.append(chord)
                self.strip_surface.append(si)
                sid += 1
        self.A, self.B = np.array(A), np.array(B)
        self.CP, self.N = np.array(CP), np.array(N)
        self.area = np.array(AREA)
        self.strip = np.array(STRIP)
        self.nstrip = sid
        self.strip_chord = np.array(CH)
        self.strip_surface = np.array(self.strip_surface)
        self.strip_area = np.bincount(self.strip, self.area, sid)
        self.MID = 0.5 * (self.A + self.B)
        self.L = self.B - self.A
        w = np.bincount(self.strip, minlength=sid).astype(float)
        self.strip_pt = np.stack([np.bincount(self.strip, self.MID[:, k], sid) / w for k in range(3)], 1)
        self.clmax = np.array([surfaces[k].clmax for k in self.strip_surface])
        # 失速後モデル用: 翼素の面積重心と平均法線
        CEN = np.array(CEN)
        self.strip_cen = np.stack([np.bincount(self.strip, CEN[:, k] * self.area, sid) for k in range(3)], 1)             / self.strip_area[:, None]
        sn = np.stack([np.bincount(self.strip, self.N[:, k] * self.area, sid) for k in range(3)], 1)
        self.strip_n = sn / np.linalg.norm(sn, axis=1)[:, None]

        aic = _horseshoe_vel(self.CP, self.A, self.B, far, core)
        self.AIC = (aic * self.N[:, None, :]).sum(-1)
        self.AMID = _horseshoe_vel(self.MID, self.A, self.B, far, core)
        self._lu = np.linalg.inv(self.AIC)
        self.set_cg(cg_m)

    def _uq(self, r):
        d = r - self.cg
        return np.stack([-d[:, 2], np.zeros(len(d)), d[:, 0]], 1)

    def set_cg(self, cg_m):
        self.cg = np.asarray(cg_m, float)
        N = self.N
        self.Gx = self._lu @ (-N[:, 0])
        self.Gz = self._lu @ (-N[:, 2])
        self.Gq = self._lu @ (-(self._uq(self.CP) * N).sum(1))
        self.Ux = np.einsum('mnk,n->mk', self.AMID, self.Gx)
        self.Uz = np.einsum('mnk,n->mk', self.AMID, self.Gz)
        self.Uq = np.einsum('mnk,n->mk', self.AMID, self.Gq)
        self.UQ_MID = self._uq(self.MID)
        self.UQ_STRIP = self._uq(self.strip_pt)
        self.UQ_CEN = self._uq(self.strip_cen)
        self.body_arm = self.body['center_m'] - self.cg

    def force(self, ux, uz, q, detail=False):
        G = ux * self.Gx + uz * self.Gz + q * self.Gq
        Uind = ux * self.Ux + uz * self.Uz + q * self.Uq
        # 翼素ごとの流速・循環・断面揚力係数
        Us = np.array([ux, 0.0, uz]) + q * self.UQ_STRIP
        Vs = np.maximum(np.linalg.norm(Us, axis=1), 1e-6)
        Gs = np.bincount(self.strip, G, self.nstrip)
        cl_lin = 2 * Gs / (Vs * self.strip_chord)
        over = np.abs(cl_lin) > self.clmax
        cl = cl_lin.copy()
        if over.any():
            f = np.ones(self.nstrip)
            f[over] = self.clmax[over] / np.abs(cl_lin[over])
            dG = G * (f[self.strip] - 1)
            G = G + dG
            Uind = Uind + np.einsum('mnk,n->mk', self.AMID, dG)
            cl = cl_lin * f
        Umid = np.array([ux, 0.0, uz]) + q * self.UQ_MID + Uind
        F = RHO * G[:, None] * np.cross(Umid, self.L)
        # 形状抗力(翼素ごと、局所の流れ方向)
        re = Vs * self.strip_chord / NU
        cd = np.empty(self.nstrip)
        for si, s in enumerate(self.surfaces):
            m = self.strip_surface == si
            cd[m] = s.polar(cl[m], re[m])
        dalpha = np.where(over, (np.abs(cl_lin) - self.clmax) / (2 * np.pi), 0.0)
        cd = cd + 1.8 * np.sin(np.minimum(dalpha, np.pi / 2)) ** 2
        Dp = (0.5 * RHO * Vs * self.strip_area * cd)[:, None] * Us
        # 大迎角(翼素の局所迎角 20°→35°)では VLM から平板の垂直力モデルへ滑らかに切り替える。
        # VLM は後流を機体後方へ固定しているので、失速・テールスライド・宙返りの領域は扱えない
        Uc = np.array([ux, 0.0, uz]) + q * self.UQ_CEN
        Vc = np.maximum(np.linalg.norm(Uc, axis=1), 1e-6)
        un = (Uc * self.strip_n).sum(1)
        a_loc = np.degrees(np.arcsin(np.clip(np.abs(un) / Vc, 0, 1)))
        back = (Uc[:, 0] < 0)                                  # 後ろから風を受けている
        a_loc = np.where(back, 90.0 + (90.0 - a_loc), a_loc)
        x = np.clip((a_loc - 20.0) / 15.0, 0, 1)
        w = x * x * (3 - 2 * x)
        Fpost = (0.6 * RHO * Vc * un * self.strip_area)[:, None] * self.strip_n
        wp = (1 - w)[self.strip][:, None]
        F = F * wp
        Dp = Dp * (1 - w)[:, None]
        Fpost = Fpost * w[:, None]
        Ftot = F.sum(0) + Dp.sum(0) + Fpost.sum(0)
        M = (np.cross(self.MID - self.cg, F).sum(0) + np.cross(self.strip_pt - self.cg, Dp).sum(0)
             + np.cross(self.strip_cen - self.cg, Fpost).sum(0))
        # 胴体の抗力(重心付近の流れ方向)
        Ub = np.array([ux, 0.0, uz])
        Vb = math.hypot(ux, uz)
        if Vb > 1e-6:
            reL = max(Vb * self.body['length_m'] / NU, 1e3)
            cf = 1.328 / math.sqrt(reL) if reL < 5e5 else 0.074 / reL ** 0.2
            Db = 0.5 * RHO * Vb * (cf * self.body['wet_m2'] + self.body['cdA_form']) * Ub
            Ftot = Ftot + Db
            M = M + np.cross(self.body_arm, Db)
        if detail:
            return Ftot, M, dict(G=G, cl=cl, stalled=over, cd=cd, Vs=Vs, post_w=w)
        return Ftot, M


# =====================================================================
#  まとめ: 組立機体
# =====================================================================
class Glider:
    def __init__(self, P=None, mass_json=None, ballast_g=None):
        self.P = P = P or load_params()
        self.gm, self.geo = load_geom(P)
        geo = self.geo
        body, side_area = body_mass(P, geo, self.gm)
        parts = {'body': body, 'wing': wing_mass(P, geo), 'h_tail': tail_mass(P, geo)}
        self.source = '解析モデル(glider_geom から積分)'
        if mass_json and os.path.exists(mass_json):
            with open(mass_json, encoding='utf-8') as f:
                fj = json.load(f)
            for k in parts:
                if k in fj:
                    parts[k] = parts[k].scaled_to(fj[k]['mass_g'], fj[k]['cg_mm'])
            self.source = 'Fusion の実形状(' + os.path.basename(mass_json) + ')'
        self.parts = parts
        self.side_area_mm2 = side_area

        # 空力の参照量
        c, b = P.WING_CHORD, P.WING_SPAN
        ys = np.linspace(-b / 2, b / 2, 2001)
        ch = np.array([c - geo.planform_le(y, b, P.WING_TIP_R) for y in ys])
        self.S = np.trapezoid(ch, ys) * 1e-6                       # m^2(投影前の平面形)
        self.MAC = np.trapezoid(ch ** 2, ys) / np.trapezoid(ch, ys) * 1e-3
        self.b = b * 1e-3

        wing_polar, wing_clmax = make_cambered_plate_polar(P.WING_CAMBER)
        self.surfaces = [
            Surface('wing', wing_grid(P, geo), clmax=wing_clmax, polar=wing_polar),
            Surface('h_tail', tail_grid(P, geo), clmax=0.75, polar=polar_flat_plate),
        ]
        self.struct_mass_g = sum(p.mass for p in parts.values())
        st_cg = sum(p.cg * p.mass for p in parts.values()) / self.struct_mass_g
        body_info = dict(
            length_m=P.BODY_LEN * 1e-3,
            wet_m2=2 * side_area * 1e-6,
            cdA_form=1.0 * P.BODY_T * (2 * P.NOSE_R + P.HOOK_DROP) * 1e-6,
            center_m=body.cg * 1e-3,
        )
        self.aero = Aero(self.surfaces, st_cg * 1e-3, body_info)
        self.ballast_pos = np.array([P.NOSE_CX, 0.0, P.NOSE_CZ])
        self.np_x = self.neutral_point()
        self.ballast_capacity_g = (math.pi * (P.BALLAST_D / 2) ** 2 * P.BODY_T * 1e-3) * P.BALLAST_DENSITY
        if ballast_g is None:
            ballast_g = P.BALLAST_MASS
        self.ballast_auto = ballast_g is None
        if ballast_g is None:
            ballast_g = self.ballast_for_margin(P.STATIC_MARGIN)
        self.set_ballast(ballast_g)

    # ---- 質量 ---------------------------------------------------------
    def set_ballast(self, g):
        self.ballast_g = g
        items = list(self.parts.values())
        m = self.struct_mass_g + g
        cg = (sum(p.cg * p.mass for p in items) + self.ballast_pos * g) / m
        iyy = sum(p.iyy_about(cg) for p in items)
        d = self.ballast_pos - cg
        iyy += g * (d[0] ** 2 + d[2] ** 2)
        self.mass = m * 1e-3                    # kg
        self.cg_mm = cg
        self.iyy = iyy * 1e-9                   # kg m^2
        self.aero.set_cg(cg * 1e-3)
        self.static_margin = (self.np_x - cg[0] * 1e-3) / self.MAC

    def ballast_for_margin(self, sm):
        x_target = self.np_x * 1e3 - sm * self.MAC * 1e3
        items = list(self.parts.values())
        m0 = self.struct_mass_g
        x0 = sum(p.cg[0] * p.mass for p in items) / m0
        xb = self.ballast_pos[0]
        return max(0.0, m0 * (x0 - x_target) / (x_target - xb))

    # ---- 空力係数 -------------------------------------------------------
    def coeffs(self, alpha_deg, q_hat=0.0, V=10.0):
        """迎角 alpha(機体基準線と気流の角)での CL, CD, Cm(重心まわり)"""
        a = math.radians(alpha_deg)
        ux, uz = V * math.cos(a), V * math.sin(a)
        q = q_hat * 2 * V / self.MAC
        F, M = self.aero.force(ux, uz, q)
        qS = 0.5 * RHO * V * V * self.S
        lift_dir = np.array([-math.sin(a), 0, math.cos(a)])
        drag_dir = np.array([math.cos(a), 0, math.sin(a)])
        return F @ lift_dir / qS, F @ drag_dir / qS, M[1] / (qS * self.MAC)

    def neutral_point(self):
        """CL, Cm の傾きから中立点(m、機首から)。基準は現在の重心"""
        V = 10.0
        a1, a2 = math.radians(1.0), math.radians(3.0)
        out = []
        for a in (a1, a2):
            F, M = self.aero.force(V * math.cos(a), V * math.sin(a), 0.0)
            qS = 0.5 * RHO * V * V * self.S
            L = F @ np.array([-math.sin(a), 0, math.cos(a)])
            out.append((L / qS, M[1] / (qS * self.MAC)))
        dCL = out[1][0] - out[0][0]
        dCm = out[1][1] - out[0][1]
        return self.aero.cg[0] - self.MAC * dCm / dCL

    def trim(self, V=8.0):
        """Cm = 0 の迎角と、そのときの定常滑空"""
        lo, hi = -6.0, 16.0
        f = lambda a: self.coeffs(a, V=V)[2]
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            return None
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            if fm * flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        a = 0.5 * (lo + hi)
        # 速度を反復(Re 依存の抗力と釣り合いをとる)
        W = self.mass * G
        nan = float('nan')
        for _ in range(8):
            CL, CD, _ = self.coeffs(a, V=V)
            if CL < 0.05:                               # 揚力が出ない姿勢でつり合っている → 滑空できない
                return dict(alpha=a, CL=CL, CD=CD, LD=nan, V=nan, sink=nan, gamma=nan)
            gam = math.atan2(CD, CL)
            V = math.sqrt(2 * W * math.cos(gam) / (RHO * self.S * max(CL, 1e-3)))
            lo, hi = a - 4, a + 4
            f = lambda aa: self.coeffs(aa, V=V)[2]
            flo = f(lo)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                fm = f(mid)
                if fm * flo > 0:
                    lo, flo = mid, fm
                else:
                    hi = mid
            a = 0.5 * (lo + hi)
        CL, CD, _ = self.coeffs(a, V=V)
        return dict(alpha=a, CL=CL, CD=CD, LD=CL / CD, V=V,
                    sink=V * math.sin(math.atan2(CD, CL)), gamma=math.degrees(math.atan2(CD, CL)))

    # ---- ゴムのフック位置 --------------------------------------------
    def hook_point_mm(self):
        P = self.P
        hx1 = P.HOOK_X + P.HOOK_LEN / 2
        return np.array([hx1 - P.HOOK_NOTCH_DEPTH, 0.0, self.geo.boom_bottom(hx1) - P.HOOK_NOTCH_Z])
