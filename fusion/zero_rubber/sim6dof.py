# -*- coding: utf-8 -*-
"""
零戦型ゴム動力機 6 自由度飛行シミュレーター

    python sim6dof.py                              # 既定条件(射出 9.5 m/s・30°)で 1 回飛ばす
    python sim6dof.py --v0 11 --angle 35 --bank 15 --turns 0.6
    python sim6dof.py --cg 2 --ht -1.3 --wind -1   # 重心 2 mm 後ろ、尾翼取付角 -1.3°、向かい風 1 m/s

モデル
    剛体 6 自由度(四元数)+ プロペラ回転 1 自由度 + ゴムの残り巻数 + 尾翼位置の吹き下ろし(時間遅れ)
    主翼・水平尾翼・垂直尾翼は翼素(片翼 18 / 8 / 6 本)に分け、各翼素の局所速度(ω×r を含む)から
    迎角・揚力・抗力・モーメントを求める。失速後は平板の特性へなめらかにつなぐ。
    揚力傾斜は揚力線理論の 3 次元値、ゼロ揚力角は薄翼理論、断面抗力は aero.py と同じ経験式。
    胴体: 抗力(Raymer)+ Munk の不安定モーメント(aero.py の K_f と同じ大きさ)+ 横流れ抗力。
    プロペラ: aero.py の翼素運動量理論の表(推力・トルク)。ゴムトルクの反作用・ジャイロ効果・
    後流(軸方向の増速と旋回流)を翼素に加える。ゴムはノーズのボスを通ってハブのピンに直接掛かる(軸なし)ので、
    ハブの当たり面の摩擦でトルクの一部を失い、ゴムがほどけるとプロペラは止まる(フリーホイールなし)。
    止まったプロペラは羽根の抗力(aero.py と同じ CD)を推力線の後ろ向きに出す。
    射出: ゴム式パチンコのゴムを線形ばね(戻り効率 0.8)とし、射出速度が指定値になるようばね定数を合わせる。

座標
    CAD: x 後ろ・y 右・z 上(mm、カウル前面中心が原点)
    機体軸: x 前・y 右・z 下(m、重心が原点)
    地球軸: X 射出方向(水平)・Y 右・Z 下(m、射出時に手で持っている重心の真下の地面が原点)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params as P          # noqa: E402
import geom                 # noqa: E402
import aero                 # noqa: E402
import parts as PT          # noqa: E402

RHO, G, NU = aero.RHO, aero.G, aero.NU
C_CB = np.diag([-1.0, 1.0, -1.0])          # CAD → 機体軸(軸の向き)

DEFAULTS = dict(
    cg_shift_mm=0.0,            # 重心を後ろへ動かす量 [mm](質量・慣性は同じ。数値実験用)
    ht_incidence_deg=P.HT_INCIDENCE_DEG,
    down_thrust_deg=P.DOWN_THRUST_DEG,
    right_thrust_deg=P.RIGHT_THRUST_DEG,
    rudder_deg=0.0,             # 方向舵タブ(垂直尾翼の実効取付角)。+ で機首右
    mass_scale=1.0,             # 造形部品の質量倍率(樹脂・後硬化のばらつき)
    ballast_g=None,             # おもり [g]。None なら aero.py が求めた量
    turns_frac=P.WIND_FRACTION, # 巻数(最大巻数比)
    slipstream=True,            # プロペラ後流(軸方向)を翼素に加える
    swirl=0.7,                  # 後流の旋回成分の倍率(胴体での整流を見込んで 1 より小さく)
    cl_max_wing=1.15,           # 主翼断面の最大揚力係数(4.5 % キャンバー板、Re 2〜3 万)
    cl_min_wing=-0.50,
    cl_max_tail=0.75,           # 尾翼(平板)
    drag_scale=1.0,             # 形状抵抗の倍率(感度確認用)
    rubber_e_scale=1.0,         # ゴムの取り出しエネルギーの倍率
    wind=(0.0, 0.0, 0.0),       # 地球軸の風 [m/s](X 成分 + = 追い風)
    hook_cad=None,              # 射出フック(ゴムが掛かる点)の CAD 座標 [mm]。None なら CAD の射出フック
)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# =====================================================================
#  四元数・オイラー角
# =====================================================================
def quat_from_euler(phi, th, psi):
    cr, sr = math.cos(phi / 2), math.sin(phi / 2)
    cp, sp = math.cos(th / 2), math.sin(th / 2)
    cy, sy = math.cos(psi / 2), math.sin(psi / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_to_dcm(q):
    """機体軸 → 地球軸 の回転行列"""
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]])


def quat_to_euler(q):
    q0, q1, q2, q3 = q
    phi = math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    th = math.asin(max(-1.0, min(1.0, 2 * (q0 * q2 - q3 * q1))))
    psi = math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    return phi, th, psi


# 状態ベクトルの並び
IX_POS, IX_VEL, IX_Q, IX_W, IX_OM, IX_N, IX_EPS = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), 13, 14, 15
NSTATE = 16

_BASE = {}


def base_analysis():
    """aero.py の結果(おもり・揚力傾斜・吹き下ろし・胴体の不安定化 など)。1 回だけ計算"""
    if 'R' not in _BASE:
        _BASE['R'] = aero.analyze(verbose=False)
    return _BASE['R']


# =====================================================================
#  機体モデル
# =====================================================================
class Airplane:
    def __init__(self, **over):
        cfg = dict(DEFAULTS)
        bad = set(over) - set(cfg)
        if bad:
            raise KeyError(f'不明な設定: {bad}')
        cfg.update(over)
        self.cfg = cfg
        R = base_analysis()
        self.R = R
        self.rub = aero.Rubber()
        self.prop = R['prop']
        self._mass(R)
        self._surfaces(R)
        self._fuselage(R)
        self._thrust()

    # ---------------- 質量・慣性 ----------------
    def _mass(self, R):
        cfg = self.cfg
        with open(os.path.join(HERE, 'out', 'mass_properties.json'), encoding='utf-8') as f:
            mp = json.load(f)
        self.hook_seat = mp.get('launch_hook_seat', [PT.D['LAUNCH_HOOK_X'], 0.0, -14.6])
        items = []        # (質量 g, 重心 mm(3), 重心まわり慣性 g·mm^2 (3x3))
        for k, d in mp['parts'].items():
            s = cfg['mass_scale']
            items.append((d['mass_g'] * s, np.array(d['cg']), np.array(d['inertia_gmm2']) * s))
        for name, (m, x, z) in aero.hardware(self.rub).items():
            I = np.zeros((3, 3))
            if name.startswith('spar_rods'):
                for sy in (+1, -1):        # 左右 2 本(y = 1〜121 の棒)
                    L = P.SPAR_ROD_LEN
                    items.append((m / 2, np.array([x, sy * (1 + L / 2), z]), np.diag([0, 0, 0.0]) +
                                  np.diag([m / 2 * L * L / 12, 0, m / 2 * L * L / 12])))
                continue
            if name == 'rubber_motor':
                L = PT.D['MOTOR_HOOK_DIST']
                I = np.diag([0, m * L * L / 12, m * L * L / 12])
            items.append((m, np.array([x, 0.0, z]), I))
        mb = R['ballast'] if cfg['ballast_g'] is None else cfg['ballast_g']
        if mb > 0:
            items.append((mb, np.array([P.BALLAST_X, 0, 0.0]), np.zeros((3, 3))))
        m = sum(it[0] for it in items)
        cg = sum(it[0] * it[1] for it in items) / m
        I = np.zeros((3, 3))
        for mi, ci, Ii in items:
            d = ci - cg
            I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        cg = cg + np.array([cfg['cg_shift_mm'], 0, 0])
        self.mass = m / 1000.0
        self.ballast_g = mb
        self.cg_cad = cg
        self.I = C_CB @ I @ C_CB * 1e-9                       # kg·m^2(機体軸)
        self.I_inv = np.linalg.inv(self.I)
        # プロペラ(+スピナー)の回転軸まわりの慣性
        t = PT.FWD
        Ip = sum(t @ np.array(mp['parts'][k]['inertia_gmm2']) @ t for k in ('propeller', 'spinner'))
        self.Ip = Ip * 1e-9

    def to_body(self, p_cad):
        return (np.asarray(p_cad, float) - self.cg_cad) @ C_CB.T / 1000.0

    # ---------------- 翼素 ----------------
    def _surfaces(self, R):
        cfg = self.cfg
        rows = []    # r_cad, c_cad, s_cad, area_mm2, chord_mm, kind
        # 主翼(右翼の局所 s を使い、左翼は y を鏡映)
        z0 = PT._z0()
        S_TIP = PT.S_TIP
        n = 18
        ub = 1 - np.cos(np.linspace(0, math.pi / 2, n + 1))      # 翼端に密
        sb = ub * S_TIP
        for side in (+1, -1):
            for i in range(n):
                s = 0.5 * (sb[i] + sb[i + 1])
                ds = sb[i + 1] - sb[i]
                x_le, c = geom.wing_planform(s / S_TIP, P)
                th = PT.theta(s)
                xq = x_le + 0.25 * c
                p2 = PT.twist2d(np.array([[xq, PT.camber_z(xq, s)]]), s)
                r = PT.to_world(p2, s, z0)[0]
                cvec = np.array([-math.cos(th), -math.sin(th) * PT.SG, math.sin(th) * PT.CG])
                svec = np.array([0.0, PT.CG, PT.SG])                  # 右翼: 外向き・上向き
                if side < 0:
                    r = r * [1, -1, 1]
                    cvec = cvec * [1, -1, 1]
                    svec = np.array([0.0, PT.CG, -PT.SG])             # 左翼でも「右向き」にとる
                rows.append((r, cvec, svec, c * ds, c, 0))
        # 水平尾翼(ピボットまわりに取付角だけ回す)
        hx, zp = PT.D['HT_PIVOT_X'], PT.ht_pivot_z()
        mid = PT.ht_levels()[2]
        Rt = geom.rot_matrix('y', cfg['ht_incidence_deg'])
        piv = np.array([hx, 0, zp])
        half = P.HT_SPAN / 2
        nt = 8
        ub = 1 - np.cos(np.linspace(0, math.pi / 2, nt + 1))
        for side in (+1, -1):
            for i in range(nt):
                e = 0.5 * (ub[i] + ub[i + 1])
                de = ub[i + 1] - ub[i]
                x_le, c = geom.ht_planform(e, P)
                r = Rt @ (np.array([x_le + 0.25 * c, side * e * half, mid]) - piv) + piv
                rows.append((r, Rt @ np.array([-1.0, 0, 0]), np.array([0.0, 1, 0]), c * de * half, c, 1))
        # 垂直尾翼(水平尾翼の上に立つ。方向舵タブは取付角として入れる)
        zr = PT.ht_levels()[3]
        nv = 6
        dl = math.radians(cfg['rudder_deg'])
        Sv_geo = 0.0
        vt = []
        for i in range(nv):
            f = (i + 0.5) / nv
            x0 = P.VT_ROOT_X0 + (P.VT_TIP_X0 - P.VT_ROOT_X0) * f
            x1 = P.VT_ROOT_X1 + (P.VT_TIP_X1 - P.VT_ROOT_X1) * f
            c = x1 - x0
            r = Rt @ (np.array([x0 + 0.25 * c, 0, zr + f * P.VT_HEIGHT]) - piv) + piv
            # 機体軸で c = (cos δ, -sin δ, 0)(+δ で後縁が右 = 機首右)→ CAD へ
            cvec = Rt @ np.array([-math.cos(dl), -math.sin(dl), 0.0])
            vt.append([r, cvec, Rt @ np.array([0, 0, 1.0]), c * P.VT_HEIGHT / nv, c, 2])
            Sv_geo += c * P.VT_HEIGHT / nv
        for v in vt:
            v[3] *= R['Sv'] / Sv_geo          # 上端の丸めを含めた面積に合わせる
            rows.append(tuple(v))

        self.r = np.array([self.to_body(rw[0]) for rw in rows])
        self.c = unit(np.array([C_CB @ rw[1] for rw in rows]))
        self.s = unit(np.array([C_CB @ rw[2] for rw in rows]))
        self.n = np.cross(self.s, self.c)                    # 正の揚力側
        self.A = np.array([rw[3] for rw in rows]) * 1e-6
        self.ch = np.array([rw[4] for rw in rows]) * 1e-3
        self.kind = np.array([rw[5] for rw in rows])
        wing, ht, vtm = self.kind == 0, self.kind == 1, self.kind == 2
        self.is_wing, self.is_ht = wing, ht
        # 断面特性
        AR, ARt = R['AR'], R['ARt']
        Av = 2 * P.VT_HEIGHT ** 2 / R['Sv']                   # 胴体・水平尾翼の端板効果で 2 倍
        a_v = 2 * math.pi * 0.9 * Av / (2 + math.sqrt(Av * Av + 4))
        self.a = np.where(wing, R['CLa'], np.where(ht, R['CLat'], a_v))
        self.a0 = np.where(wing, R['aL0_2d'], 0.0)
        self.clmax = np.where(wing, cfg['cl_max_wing'], cfg['cl_max_tail'])
        self.clmin = np.where(wing, cfg['cl_min_wing'], -cfg['cl_max_tail'])
        self.cm = np.where(wing, R['cm4'], 0.0)
        self.k_ind = np.where(wing, 1 / (math.pi * R['e'] * aero.E_FACTOR * AR),
                              np.where(ht, 1 / (math.pi * R['et'] * ARt), 1 / (math.pi * 0.9 * Av)))
        self.eta_q = np.where(wing, 1.0, 0.90)               # 尾翼の動圧比
        self.S = R['S'] * 1e-6
        self.mac = R['mac'] * 1e-3
        self.b = P.WING_SPAN * 1e-3
        self.eps_k = 2 / (math.pi * AR) * 0.85               # ε = k CL(aero.py と同じ)
        self.lt = R['lt'] * 1e-3
        x_cad_ht = P.HT_LE_X + 0.25 * P.HT_ROOT_CHORD
        self.ht_x = x_cad_ht

    # ---------------- 胴体 ----------------
    def _fuselage(self, R):
        self.wet = R['wet_fus']
        self.r_fus = self.to_body([100.0, 0, 0])
        self.K_munk = R['dCm_fus'] * self.S * self.mac       # [m^3]  M = K q sin2α/2
        xs = np.linspace(0, P.FUS_LEN, 9)
        segs = []
        for x0, x1 in zip(xs[:-1], xs[1:]):
            xm = 0.5 * (x0 + x1)
            a, zt, zb, _, _ = PT.fus_dims(xm)
            segs.append((self.to_body([xm, 0, 0.5 * (zt + zb)]), (x1 - x0) * 2 * a * 1e-6, (x1 - x0) * (zt - zb) * 1e-6))
        self.fus_r = np.array([s[0] for s in segs])
        self.fus_Aplan = np.array([s[1] for s in segs])      # 上から見た面積(z 方向の横流れ)
        self.fus_Aside = np.array([s[2] for s in segs])      # 横から見た面積(y 方向)
        self.cd_misc_area = 0.004 * self.S

    # ---------------- 推力線・フック ----------------
    def _thrust(self):
        cfg = self.cfg
        Ry = geom.rot_matrix('y', -cfg['down_thrust_deg'])
        Rz = geom.rot_matrix('z', -cfg['right_thrust_deg'])
        fwd = Rz @ Ry @ np.array([-1.0, 0, 0])
        self.t_hat = unit(C_CB @ fwd)
        self.r_prop = self.to_body(fwd * PT.D['PROP_S'])
        self.R_disk = P.PROP_D / 2000
        self.A_disk = math.pi * self.R_disk ** 2
        hk = cfg['hook_cad'] if cfg['hook_cad'] is not None else self.hook_seat
        self.hook_cad = np.array(hk, float)
        self.r_hook = self.to_body(hk)
        self.hook_behind_prop = True          # フックはプロペラより後ろ → ゴムがプロペラ面を横切る
        self.k_fric = self.rub.hub_friction()                 # ハブの当たり面の摩擦で失うトルクの割合
        self.Q_dis = 0.03 * self.rub.Q_max                    # これより弱いとプロペラは止まる(残りの巻数は使えない)
        self.prop_lock = True                                 # フリーホイールなし: ゴムが切れたらプロペラは止まる

    def rubber_torque(self, N):
        return self.rub.torque(N)

    # ---------------- 力とモーメント ----------------
    def forces(self, x, engaged, band, wind_E):
        """機体軸の 力 F, モーメント M(重心まわり)と補助量"""
        v = x[IX_VEL]
        w = x[IX_W]
        Cbe = quat_to_dcm(x[IX_Q])                            # 機体 → 地球
        wind_B = Cbe.T @ wind_E
        Om = max(x[IX_OM], 0.0)
        N = x[IX_N]
        eps = x[IX_EPS]
        cfg = self.cfg

        # --- プロペラ ---
        vp = v + np.cross(w, self.r_prop) - wind_B
        Vax = float(vp @ self.t_hat)
        T, Qa = self.prop.perf(max(Vax, 0.0), Om / (2 * math.pi))
        Qr = self.rubber_torque(N) * (1 - self.k_fric) if engaged else 0.0

        # --- 翼素 ---
        vr = v + np.cross(w, self.r) - wind_B                 # 翼素の対気速度(機体軸)
        if cfg['slipstream'] and T > 0:
            Vd = max(Vax, 0.0)
            dv = math.sqrt(Vd * Vd + 2 * T / (RHO * self.A_disk)) - Vd       # 遠方の増速
            rel = self.r - self.r_prop
            l = rel @ self.t_hat                                              # プロペラ面からの距離(後ろ +)
            l = -l
            perp = rel + np.outer(l, self.t_hat)                              # 推力軸からの垂直成分
            rad = np.linalg.norm(perp, axis=1)
            k = 0.5 * (1 + l / np.sqrt(self.R_disk ** 2 + l * l))
            Vs = Vd + dv * k
            Rs = self.R_disk * np.sqrt((Vd + dv / 2) / np.maximum(Vs, 1e-3))
            inside = (l > 0) & (rad < Rs)
            vr = vr + np.where(inside[:, None], (dv * k)[:, None] * self.t_hat[None, :], 0.0)
            if cfg['swirl'] > 0:
                om_s = 2 * Qa / (RHO * np.maximum(Vs, 0.5) * math.pi * Rs ** 4) * cfg['swirl']
                # 空気が推力軸まわりにプロペラと同じ向きに回る → 翼素から見た相対速度はその逆
                swirl = np.cross(self.t_hat[None, :] * om_s[:, None], perp)
                vr = vr - np.where(inside[:, None], swirl, 0.0)
        vs = vr - np.sum(vr * self.s, 1)[:, None] * self.s    # スパン方向成分を除く
        Vn = np.linalg.norm(vs, axis=1)
        vh = vs / np.maximum(Vn, 1e-9)[:, None]
        alpha = np.arctan2(-np.sum(vs * self.n, 1), np.sum(vs * self.c, 1))
        alpha = alpha - np.where(self.kind == 1, eps, 0.0)
        re = np.maximum(Vn * self.ch / NU, 2000.0)
        cl, cd, sig = self.section(alpha, re)
        q = 0.5 * RHO * Vn * Vn * self.eta_q
        Ldir = np.cross(self.s, vh)
        dF = (q * self.A)[:, None] * (cl[:, None] * Ldir - cd[:, None] * vh)
        dM = np.cross(self.r, dF) + (q * self.A * self.ch * self.cm)[:, None] * self.s
        F = dF.sum(0)
        M = dM.sum(0)
        # 主翼 CL(吹き下ろし用): 主翼翼素の揚力の上向き成分 / (q∞ S)
        Vcg = v - wind_B
        V = float(np.linalg.norm(Vcg))
        q_inf = 0.5 * RHO * max(V, 0.1) ** 2
        CLw = float(np.sum((q * self.A * cl)[self.is_wing] * -Ldir[self.is_wing, 2])) / (q_inf * self.S)

        # --- 胴体 ---
        vhat = Vcg / max(V, 1e-6)
        Dq = aero.fuselage_cd_area(max(V, 0.5), self.wet, P.FUS_LEN, 28.0) * cfg['drag_scale']
        Ff = -q_inf * (Dq + self.cd_misc_area) * vhat
        F += Ff
        M += np.cross(self.r_fus, Ff)
        xb = np.array([1.0, 0, 0])
        M += -self.K_munk * q_inf * np.cross(xb, vhat) * float(xb @ vhat)
        vf = v + np.cross(w, self.fus_r) - wind_B
        vfy, vfz = vf[:, 1], vf[:, 2]
        Fc = np.zeros_like(vf)
        Fc[:, 1] = -0.5 * RHO * 1.0 * self.fus_Aside * np.abs(vfy) * vfy
        Fc[:, 2] = -0.5 * RHO * 1.0 * self.fus_Aplan * np.abs(vfz) * vfz
        F += Fc.sum(0)
        M += np.cross(self.fus_r, Fc).sum(0)

        # --- 推力・ゴムの反作用・ジャイロ ---
        Ft = T * self.t_hat
        F += Ft
        M += np.cross(self.r_prop, Ft)
        M += -Qr * self.t_hat
        # --- パチンコ ---
        Fband = 0.0
        if band is not None:
            hook_E = x[IX_POS] + Cbe @ self.r_hook
            d = band['anchor'] - hook_E
            L = float(np.linalg.norm(d))
            if L > band['L0']:
                Fb = band['k'] * (L - band['L0']) * band['eta'] * d / L
                FbB = Cbe.T @ Fb
                F += FbB
                M += np.cross(self.r_hook, FbB)
                Fband = float(np.linalg.norm(Fb))
        aux = dict(T=T, Qa=Qa, Qr=Qr, V=V, CLw=CLw, alpha_w=alpha[self.is_wing], sig=sig, Fband=Fband,
                   F_aero=F.copy())
        return F, M, aux

    def section(self, alpha, re):
        """断面の cl, cd と失速度合い σ(0 = 付着、1 = 完全はく離)"""
        a, a0 = self.a, self.a0
        cl_lin = a * (alpha - a0)
        ratio = np.where(cl_lin > 0, cl_lin / self.clmax, cl_lin / self.clmin)
        cl_att = cl_lin / (1 + np.minimum(ratio, 50.0) ** 8) ** 0.125
        a_sp = a0 + self.clmax / a
        a_sn = a0 + self.clmin / a
        z1 = np.clip((alpha - (a_sp + 0.05)) / 0.025, -50, 50)
        z2 = np.clip(((a_sn - 0.05) - alpha) / 0.025, -50, 50)
        sig = np.clip(1 / (1 + np.exp(-z1)) + 1 / (1 + np.exp(-z2)), 0, 1)
        sa, ca = np.sin(alpha), np.cos(alpha)
        cl_fp = 1.8 * sa * ca
        cd_fp = 1.8 * sa * sa + 0.02
        wing = self.kind == 0
        cd0 = np.where(wing, 0.024 * (re / 3.0e4) ** -0.35 + 0.035 * (cl_att - 0.60) ** 2,
                       2.66 / np.sqrt(re) * 1.25 + 0.06 * cl_att ** 2) * self.cfg['drag_scale']
        cd_att = cd0 + self.k_ind * cl_att ** 2
        cl = (1 - sig) * cl_att + sig * cl_fp
        cd = (1 - sig) * cd_att + sig * cd_fp
        return cl, cd, sig

    # ---------------- 運動方程式 ----------------
    def deriv(self, x, engaged, band, wind_E):
        F, M, aux = self.forces(x, engaged, band, wind_E)
        v, w, q = x[IX_VEL], x[IX_W], x[IX_Q]
        Cbe = quat_to_dcm(q)
        F = F + Cbe.T @ np.array([0, 0, self.mass * G])
        Om = max(x[IX_OM], 0.0)
        Hp = self.Ip * Om * self.t_hat
        dx = np.zeros(NSTATE)
        dx[IX_POS] = Cbe @ v
        dx[IX_VEL] = F / self.mass - np.cross(w, v)
        p, qq, r = w
        q0, q1, q2, q3 = q
        dx[IX_Q] = 0.5 * np.array([-q1 * p - q2 * qq - q3 * r, q0 * p + q2 * r - q3 * qq,
                                   q0 * qq - q1 * r + q3 * p, q0 * r + q1 * qq - q2 * p])
        dx[IX_W] = self.I_inv @ (M - np.cross(w, self.I @ w + Hp))
        Qnet = aux['Qr'] - aux['Qa']
        dOm = Qnet / self.Ip
        if x[IX_OM] <= 0 and dOm < 0:
            dOm = 0.0
        if not engaged and self.prop_lock:
            dOm = 0.0             # ゴムがほどけたらプロペラは止まる(simulate で Ω = 0 にする)
        if aux['Fband'] > 0 and band is not None and band.get('locks_prop', True):
            dOm = 0.0             # 張ったパチンコのゴムがプロペラ面を横切り、羽根を止めている
        dx[IX_OM] = dOm
        dx[IX_N] = -Om / (2 * math.pi) if engaged else 0.0
        if aux['Fband'] > 0 and band is not None and band.get('locks_prop', True):
            dx[IX_N] = 0.0
        tau = self.lt / max(aux['V'], 1.0)
        dx[IX_EPS] = (self.eps_k * aux['CLw'] - x[IX_EPS]) / tau
        return dx, aux


# =====================================================================
#  シミュレーション
# =====================================================================
def initial_state(ac, angle_deg, bank_deg=0.0, heading_deg=0.0, V0=0.0, h0=1.5, turns_frac=None):
    x = np.zeros(NSTATE)
    th = math.radians(angle_deg)
    q = quat_from_euler(math.radians(bank_deg), th, math.radians(heading_deg))
    x[IX_POS] = [0, 0, -h0]
    x[IX_Q] = q
    x[IX_VEL] = [V0, 0, 0]
    tf = ac.cfg['turns_frac'] if turns_frac is None else turns_frac
    # ゴムのエネルギー倍率は巻数で表す(トルク曲線の形は同じ)
    x[IX_N] = tf * ac.rub.N_max
    x[IX_EPS] = 0.0
    return x


def band_rel_through_cg(ac):
    """張力線が重心を通るときの、機体軸に対するゴムの向き [°](- = 機首より下向きに引く)"""
    r = ac.r_hook
    return math.degrees(math.atan2(-r[2], r[0]))


def make_band(ac, x0, k, band_rel_deg, L0=0.20, stretch=0.40, eta=0.80):
    """手で引いた位置 x0 のフックから、機体軸に対して band_rel_deg の向きに L0 + stretch 先がパチンコの支点"""
    Cbe = quat_to_dcm(x0[IX_Q])
    hook = x0[IX_POS] + Cbe @ ac.r_hook
    b = math.radians(band_rel_deg)
    e = Cbe @ np.array([math.cos(b), 0, -math.sin(b)])
    return dict(anchor=hook + (L0 + stretch) * e, L0=L0, k=k, eta=eta, stretch=stretch,
                locks_prop=ac.hook_behind_prop)


def rk4(ac, x, dt, engaged, band, wind):
    k1, aux = ac.deriv(x, engaged, band, wind)
    k2, _ = ac.deriv(x + 0.5 * dt * k1, engaged, band, wind)
    k3, _ = ac.deriv(x + 0.5 * dt * k2, engaged, band, wind)
    k4, _ = ac.deriv(x + dt * k3, engaged, band, wind)
    xn = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    xn[IX_Q] /= np.linalg.norm(xn[IX_Q])
    if xn[IX_OM] < 0:
        xn[IX_OM] = 0.0
    return xn, aux


def simulate(ac, v0=9.5, angle=30.0, bank=0.0, heading=0.0, h0=1.5, t_end=60.0, dt=2e-3,
             launch='band', band_k=None, turns_frac=None, x_init=None, powered=True, rec_dt=0.02,
             stop_after_release=False, band_rel=None, aim_err=0.0):
    """1 回の飛行。launch='band'(パチンコ)/'free'(初速 v0 で機体軸方向に放す)。
    angle: 射出方向(パチンコのゴムの向き)の仰角。band_rel: 機体軸に対するゴムの向き [°]
    (None なら張力線が重心を通る向き)。aim_err: 持ち方の誤差 [°](+ で機首が上)"""
    if band_rel is None:
        band_rel = band_rel_through_cg(ac) if launch == 'band' else 0.0
    br = band_rel - aim_err
    wind = np.array(ac.cfg['wind'], float)
    if x_init is not None:
        x = np.array(x_init, float)
        band = None
    else:
        x = initial_state(ac, angle - br if launch == 'band' else angle, bank, heading,
                          V0=(v0 if launch == 'free' else 0.0), h0=h0, turns_frac=turns_frac)
        band = None
        if launch == 'band':
            k = band_k if band_k is not None else calibrate_band(ac, v0, angle, bank, h0, turns_frac, br)
            band = make_band(ac, x, k, br)
    if not powered:
        x[IX_N] = 0.0
    engaged = powered and x[IX_N] > 0
    t = 0.0
    rec = []
    ev = dict(t_release=0.0 if band is None else None, V_release=None, t_motor_end=None, h_motor_end=None,
              x_motor_end=None, landed=False)
    next_rec = 0.0
    n_max = n_min = 1.0
    peak = dict(alpha=-9, sig=0.0, F_band=0.0, V_min=99.0, h_max=-x[IX_POS][2])
    path = 0.0
    loop = False
    while t < t_end:
        h_step = 2e-4 if band is not None else dt
        xn, aux = rk4(ac, x, h_step, engaged, band, wind)
        # 補助量(記録・判定)
        F = aux['F_aero']
        nz = -F[2] / (ac.mass * G)
        V = aux['V']
        phi, th, psi = quat_to_euler(xn[IX_Q])
        vb = x[IX_VEL] - quat_to_dcm(x[IX_Q]).T @ wind
        al = math.atan2(vb[2], vb[0])
        be = math.asin(max(-1, min(1, vb[1] / max(V, 1e-6))))
        if t >= next_rec - 1e-12:
            rec.append([t, *x[IX_POS], math.degrees(phi), math.degrees(th), math.degrees(psi), V,
                        math.degrees(al), math.degrees(be), x[IX_OM] / (2 * math.pi), x[IX_N], aux['T'], aux['Qr'] * 1000,
                        nz, aux['CLw'], float(np.max(aux['sig'][ac.is_wing])), *x[IX_W]])
            next_rec += rec_dt
        if band is None:
            n_max, n_min = max(n_max, nz), min(n_min, nz)
            peak['alpha'] = max(peak['alpha'], math.degrees(al))
            peak['sig'] = max(peak['sig'], float(np.max(aux['sig'][ac.is_wing])))
            if t > 0.3:
                peak['V_min'] = min(peak['V_min'], V)
            if abs(math.degrees(phi)) > 100 or (abs(th) > math.radians(85)):
                loop = True
        peak['F_band'] = max(peak['F_band'], aux['Fband'])
        peak['h_max'] = max(peak['h_max'], -xn[IX_POS][2])
        dpos = xn[IX_POS] - x[IX_POS]
        path += math.hypot(dpos[0], dpos[1])
        x = xn
        t += h_step
        # イベント
        if band is not None:
            hook = x[IX_POS] + quat_to_dcm(x[IX_Q]) @ ac.r_hook
            if np.linalg.norm(band['anchor'] - hook) <= band['L0'] or t > 0.5:
                band = None
                ev['t_release'] = t
                ev['V_release'] = float(np.linalg.norm(x[IX_VEL]))
                ev['x_release'] = x.copy()
                if stop_after_release:
                    break
        if engaged and (x[IX_N] <= 0 or ac.rubber_torque(x[IX_N]) < ac.Q_dis):
            engaged = False
            if ac.prop_lock:
                x[IX_OM] = 0.0
            ev['t_motor_end'] = t
            ev['h_motor_end'] = -x[IX_POS][2]
            ev['x_motor_end'] = float(x[IX_POS][0])
        if -x[IX_POS][2] <= 0.0 and t > 0.05:
            ev['landed'] = True
            break
    rec = np.array(rec)
    pos = x[IX_POS]
    out = dict(rec=rec, t_flight=t, x_land=float(pos[0]), y_land=float(pos[1]),
               range=float(math.hypot(pos[0], pos[1])), path=path, n_max=n_max, n_min=n_min, loop=loop,
               final=x, **ev, **{k: v for k, v in peak.items()})
    return out


REC_COLS = ['t', 'X', 'Y', 'Z', 'phi', 'theta', 'psi', 'V', 'alpha', 'beta', 'n_prop', 'N_left', 'T', 'Q_mNm',
            'nz', 'CLw', 'stall', 'p', 'q', 'r']

_BAND_CACHE = {}


def calibrate_band(ac, v0, angle, bank=0.0, h0=1.5, turns_frac=None, br=None):
    """射出速度が v0 になるパチンコのばね定数 [N/m](割線法)"""
    br = band_rel_through_cg(ac) if br is None else br
    key = (id(ac), round(v0, 3), round(angle, 2), round(bank, 2), round(h0, 2), turns_frac, round(br, 3))
    if key in _BAND_CACHE:
        return _BAND_CACHE[key]
    x0 = initial_state(ac, angle - br, bank, 0.0, 0.0, h0, turns_frac)
    b = make_band(ac, x0, 1.0, br)
    k = (ac.mass * v0 * v0) / (b['eta'] * b['stretch'] ** 2)
    ks, vs = [], []
    for _ in range(8):
        r = simulate(ac, v0, angle, bank, h0=h0, band_k=k, turns_frac=turns_frac, stop_after_release=True,
                     band_rel=br)
        ks.append(k)
        vs.append(r['V_release'])
        if abs(r['V_release'] - v0) < 0.01:
            break
        if len(ks) >= 2 and abs(vs[-1] - vs[-2]) > 1e-6:
            k = ks[-1] + (v0 - vs[-1]) * (ks[-1] - ks[-2]) / (vs[-1] - vs[-2])
        else:
            k = k * (v0 / r['V_release']) ** 2
    _BAND_CACHE[key] = k
    return k


# =====================================================================
#  釣り合い(定常滑空)と線形化
# =====================================================================
def state_from(ac, u, v, w, p, q, r, phi, th, Om=0.0, eps=0.0, N=0.0, h=50.0):
    x = np.zeros(NSTATE)
    x[IX_POS] = [0, 0, -h]
    x[IX_VEL] = [u, v, w]
    x[IX_W] = [p, q, r]
    x[IX_Q] = quat_from_euler(phi, th, 0.0)
    x[IX_OM] = Om
    x[IX_N] = N
    x[IX_EPS] = eps
    return x


def trim_glide(ac, V_guess=7.2):
    """ゴムが切れた後の直線定常滑空(縦の釣り合い)。未知数 u, w, θ, Ω, ε
    (プロペラが止まる設定では Ω = 0 のまま動かない)"""
    z = np.array([V_guess, V_guess * 0.05, -0.12, 0.0 if ac.prop_lock else 2 * math.pi * 30, 0.05])

    def res(z):
        u, w, th, Om, eps = z
        if ac.prop_lock:
            Om = 0.0
        x = state_from(ac, u, 0, w, 0, 0, 0, 0, th, Om, eps)
        dx, aux = ac.deriv(x, False, None, np.zeros(3))
        return np.array([dx[3], dx[5], dx[11], dx[IX_OM] * 1e-4, dx[IX_EPS]]), aux
    for _ in range(60):
        r0, _ = res(z)
        if np.max(np.abs(r0)) < 1e-9:
            break
        J = np.zeros((5, 5))
        for j in range(5):
            dz = np.zeros(5)
            dz[j] = 1e-6 * max(1.0, abs(z[j]))
            J[:, j] = (res(z + dz)[0] - res(z - dz)[0]) / (2 * dz[j])
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        lam = 1.0
        for _ in range(20):
            if np.linalg.norm(res(z + lam * step)[0]) < np.linalg.norm(r0):
                break
            lam *= 0.5
        z = z + lam * step
    u, w, th, Om, eps = z
    if ac.prop_lock:
        Om = 0.0
    x = state_from(ac, u, 0, w, 0, 0, 0, 0, th, Om, eps)
    _, aux = ac.deriv(x, False, None, np.zeros(3))
    V = math.hypot(u, w)
    alpha = math.atan2(w, u)
    gamma = th - alpha
    F = aux['F_aero']
    # 揚力・抗力(風軸)
    xw = np.array([math.cos(alpha), 0, math.sin(alpha)])
    zw = np.array([-math.sin(alpha), 0, math.cos(alpha)])
    Dr = -float(F @ xw)
    L = -float(F @ zw)
    qS = 0.5 * RHO * V * V * ac.S
    return dict(x=x, V=V, alpha=alpha, theta=th, gamma=gamma, sink=-V * math.sin(gamma), LD=L / Dr,
                CL=L / qS, CD=Dr / qS, n_prop=Om / (2 * math.pi), eps=eps, res=float(np.max(np.abs(res(z)[0]))))


def retrim_incidence(over, CL=0.70, lo=-5.0, hi=2.0):
    """設定 over のもとで、ゴムが切れた後の滑空が CL になる水平尾翼取付角 [°](二分法)。
    重心を動かしたら尾翼の調整ねじで合わせ直す、という実際の手順に相当。取付角を + にすると CL は下がる"""
    def cl_at(inc):
        o = dict(over)
        o['ht_incidence_deg'] = inc
        a = Airplane(**o)
        for vg in (7.2, 5.5, 10.0, 14.0, 20.0):      # 高速側(頭下げ)は初期値が遠いと収束しないので解き直す
            tr = trim_glide(a, V_guess=vg)
            if tr['res'] < 1e-6:
                return float(tr['CL'])
        return float('nan')
    nose_up_ok = False        # CL が目標より大きい(頭上げ側の)釣り合いが解けたか
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        c = cl_at(mid)
        if c != c:
            # 釣り合いが解けない: 頭上げ側の解をまだ見ていなければ失速域 → 頭下げ側へ。
            # 見ていれば(それより頭下げの)高速・急降下域 → 頭上げ側へ
            if nose_up_ok:
                hi = mid
            else:
                lo = mid
        elif c > CL:
            nose_up_ok = True
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


LIN_NAMES = ['u', 'v', 'w', 'p', 'q', 'r', 'phi', 'theta', 'Omega', 'eps']


def lin_deriv(ac, y):
    u, v, w, p, q, r, phi, th, Om, eps = y
    x = state_from(ac, u, v, w, p, q, r, phi, th, Om, eps)
    dx, _ = ac.deriv(x, False, None, np.zeros(3))
    dphi = p + (q * math.sin(phi) + r * math.cos(phi)) * math.tan(th)
    dth = q * math.cos(phi) - r * math.sin(phi)
    return np.array([*dx[IX_VEL], *dx[IX_W], dphi, dth, dx[IX_OM], dx[IX_EPS]])


def linearize(ac, tr):
    x = tr['x']
    phi, th, _ = quat_to_euler(x[IX_Q])
    y0 = np.array([*x[IX_VEL], *x[IX_W], phi, th, x[IX_OM], x[IX_EPS]])
    n = len(y0)
    A = np.zeros((n, n))
    for j in range(n):
        h = 1e-5 * max(1.0, abs(y0[j]))
        e = np.zeros(n)
        e[j] = h
        A[:, j] = (lin_deriv(ac, y0 + e) - lin_deriv(ac, y0 - e)) / (2 * h)
    return A, y0


LON = [0, 2, 4, 7, 8, 9]      # u, w, q, θ, Ω, ε
LAT = [1, 3, 5, 6]            # v, p, r, φ


def modes(ac, tr):
    """線形化した行列を 縦・横 の小行列に分けて固有値を求め、モード名を付ける。
    釣り合いは左右対称なので、縦横の連成(プロペラの反トルクなど)は小さい(全体行列の固有値と比べて確認)"""
    A, y0 = linearize(ac, tr)
    res = []
    # プロペラが止まっている(Ω が動かない)ときは Ω を外す
    lon = [i for i in LON if not (ac.prop_lock and i == 8)]
    keep = [i for i in range(A.shape[0]) if not (ac.prop_lock and i == 8)]
    lam_lon = np.linalg.eigvals(A[np.ix_(lon, lon)])
    lam_lat = np.linalg.eigvals(A[np.ix_(LAT, LAT)])
    vec_lon = np.linalg.eig(A[np.ix_(lon, lon)])[1]
    # 縦: 複素根は |λ| の大きい方が短周期、小さい方がフゴイド。実根はプロペラ回転・吹き下ろし遅れ・縦の重根
    cplx = sorted([l for l in lam_lon if l.imag > 1e-6], key=abs)
    for k, l in enumerate(cplx):
        res.append(('フゴイド' if k == 0 and len(cplx) > 1 else '短周期', l))
    for i, l in enumerate(lam_lon):
        if abs(l.imag) <= 1e-6:
            sc = {0: 1 / tr['V'], 2: 1 / tr['V'], 4: 0.1, 7: 1, 8: 1 / max(y0[8], 1), 9: 10}
            v = np.abs(vec_lon[:, i]) * np.array([sc[j] for j in lon])
            nm = {8: 'プロペラ回転', 9: '吹き下ろしの遅れ'}.get(lon[int(np.argmax(v))], '縦(実根)')
            res.append((nm, l))
    cl = [l for l in lam_lat if l.imag > 1e-6]
    rl = sorted([l for l in lam_lat if abs(l.imag) <= 1e-6], key=lambda l: l.real)
    for l in cl:
        res.append(('ダッチロール', l))
    if rl:
        res.append(('ロール', rl[0]))
        for l in rl[1:]:
            res.append(('スパイラル', l))
    full = np.linalg.eigvals(A[np.ix_(keep, keep)])
    return res, A, full


def mode_text(l):
    if abs(l.imag) > 1e-6:
        wn = abs(l)
        zeta = -l.real / wn
        return f'ωn {wn:.2f} rad/s、減衰比 {zeta:.2f}、周期 {2 * math.pi / abs(l.imag):.2f} s'
    if l.real < 0:
        return f'時定数 {-1 / l.real:.3f} s(半減 {math.log(2) / -l.real:.2f} s)'
    return f'**発散** 倍増時間 {math.log(2) / l.real:.2f} s'


# =====================================================================
#  コマンド
# =====================================================================
def summary_text(r, ac):
    L = []
    if r.get('V_release') is not None:
        L.append(f"射出: {r['V_release']:.2f} m/s で離れる(t = {r['t_release']:.3f} s)、パチンコ最大張力 {r['F_band']:.1f} N")
    if r['t_motor_end'] is not None:
        L.append(f"動力終了: {r['t_motor_end']:.1f} s、高さ {r['h_motor_end']:.1f} m")
    L.append(f"最高高度 {r['h_max']:.1f} m、滞空 {r['t_flight']:.1f} s、"
             f"着地点 ({r['x_land']:.1f}, {r['y_land']:.1f}) m、直線距離 {r['range']:.1f} m、飛行経路長 {r['path']:.1f} m")
    L.append(f"荷重倍数 {r['n_min']:.2f}〜{r['n_max']:.2f} G、最大迎角 {r['alpha']:.1f}°、"
             f"主翼の失速度合い(最大) {r['sig']:.2f}、最低速度 {r['V_min']:.2f} m/s、宙返り {'あり' if r['loop'] else 'なし'}")
    return '\n'.join(L)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v0', type=float, default=9.5, help='射出速度 m/s')
    ap.add_argument('--angle', type=float, default=30.0, help='射出角(機体軸の上向き角)°')
    ap.add_argument('--bank', type=float, default=0.0, help='射出時のバンク角 °(+ 右翼下げ)')
    ap.add_argument('--turns', type=float, default=None, help='巻数(最大巻数比)')
    ap.add_argument('--cg', type=float, default=0.0, help='重心を後ろへ動かす量 mm')
    ap.add_argument('--ht', type=float, default=None, help='水平尾翼取付角 °')
    ap.add_argument('--rudder', type=float, default=0.0, help='方向舵タブ °(+ 機首右)')
    ap.add_argument('--wind', type=float, default=0.0, help='風 m/s(+ 追い風、- 向かい風)')
    ap.add_argument('--csv', default=None, help='時系列を CSV で保存')
    a = ap.parse_args()
    over = dict(cg_shift_mm=a.cg, rudder_deg=a.rudder, wind=(a.wind, 0, 0))
    if a.ht is not None:
        over['ht_incidence_deg'] = a.ht
    if a.turns is not None:
        over['turns_frac'] = a.turns
    ac = Airplane(**over)
    r = simulate(ac, a.v0, a.angle, a.bank)
    print(summary_text(r, ac))
    if a.csv:
        np.savetxt(a.csv, r['rec'], delimiter=',', header=','.join(REC_COLS), comments='', fmt='%.5g')


if __name__ == '__main__':
    main()
