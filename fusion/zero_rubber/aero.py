# -*- coding: utf-8 -*-
"""
零戦型ゴム動力機 空力・重量・ゴム動力・プロペラ・強度の計算(STEP 1 / STEP 6 の確認用)

    python aero.py              # 計算して out/aero_report.md に書き出す(画面にも表示)
    python aero.py --sweep      # ゴム本数・長さ・プロペラ寸法の組み合わせを比較

重量・重心は out/mass_properties.json(build.py が CAD の実形状から作る)があればそれを使い、
なければ下の ESTIMATE(手計算の見積もり)を使う。

モデル(すべて準定常の見積もり。飛行試験で補正する前提)
    主翼・尾翼   : 揚力線理論(単葉方程式、フーリエ 40 項)で揚力傾斜・ゼロ揚力角・スパン効率
    翼型         : 薄翼理論でキャンバー薄板のゼロ揚力角・Cm_ac
    抗力         : 低 Re キャンバー薄板の経験式 + 胴体摩擦(Raymer 形状係数)+ 停止プロペラ + 雑抗力
    中立点       : 尾翼容積・吹き下ろし・胴体の不安定化(Gilruth の K_f)
    プロペラ     : 翼素運動量理論(Prandtl 翼端損失、軸方向・回転方向誘導速度)
    ゴム         : 最大巻数 N_max = K L / sqrt(A)、エネルギー = e_max × 質量、
                   トルク曲線 f(x) = 0.32 tanh(x/0.15) + 0.68 x^6 (x = 残り巻数 / N_max)
    動力飛行     : 各瞬間に「トルク釣り合い」と「推力 = 抗力 + 重力成分」を満たす定常上昇を積分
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

RHO = 1.20      # kg/m^3
E_FACTOR = 0.90 # 揚力線理論のスパン効率に掛ける補正(胴体干渉・低 Re での翼端の流れ。保守側)
NU = 1.5e-5     # m^2/s
CD_STOPPED_PROP = 0.55   # 止まったプロペラの羽根の抗力係数(羽根の面積基準、ピッチ角 ~35° の平板)
G = 9.81
D = P.derived()

# CAD がまだ無いときの見積もり (質量 g, 重心 x mm, 重心 z mm)
ESTIMATE = {
    'fuselage_front': (5.6, 62.0, 0.0),
    'fuselage_rear': (2.6, 168.0, 1.0),
    'nose_plug': (0.7, 2.0, 0.0),
    'hatch': (0.25, 181.0, -6.0),
    'wing_center': (1.5, 86.0, -17.0),
    'wing_left': (3.7, 84.0, -11.0),
    'wing_right': (3.7, 84.0, -11.0),
    'h_tail': (1.7, 204.0, 13.0),
    'v_tail': (0.6, 202.0, 33.0),
    'propeller': (1.4, -8.0, 0.0),
    'spinner': (0.15, -15.0, 0.0),
}


# =====================================================================
#  翼型(薄翼理論)
# =====================================================================
def thin_airfoil(m, p, n=2000):
    """キャンバー線の ゼロ揚力角 [rad] と Cm(1/4 翼弦)"""
    th = (np.arange(n) + 0.5) / n * math.pi
    xc = 0.5 * (1 - np.cos(th))
    _, dy = geom.camber(xc, m, p)
    dth = math.pi / n
    aL0 = -1 / math.pi * np.sum(dy * (np.cos(th) - 1)) * dth
    A1 = 2 / math.pi * np.sum(dy * np.cos(th)) * dth
    A2 = 2 / math.pi * np.sum(dy * np.cos(2 * th)) * dth
    cm4 = math.pi / 4 * (A2 - A1)
    return aL0, cm4


# =====================================================================
#  揚力線理論
# =====================================================================
def lifting_line(pf, semi_span, a0, twist_fn, N=40):
    """pf(eta)->(x_le,c) [mm]、twist_fn(eta)[rad](付け根基準)。
    戻り値: CLa [1/rad], aL0 [rad, 付け根基準(2D のゼロ揚力角は含めない)], e, S [mm^2], AR"""
    b = 2 * semi_span
    S, mac, _, _ = geom.area_mac(pf, semi_span)
    AR = b * b / S
    th = np.array([(i + 0.5) * math.pi / (2 * N) for i in range(N)])   # 0..pi/2(片翼)
    eta = np.cos(th)
    c = np.array([pf(e)[1] for e in eta])
    c = np.maximum(c, 1e-3 * semi_span)
    n_odd = np.arange(1, 2 * N, 2)
    M = np.zeros((N, N))
    for i in range(N):
        s = math.sin(th[i])
        M[i] = np.sin(n_odd * th[i]) * (4 * b / (a0 * c[i]) + n_odd / s)

    def solve(alpha):
        A = np.linalg.solve(M, alpha)
        CL = math.pi * AR * A[0]
        CDi_k = math.pi * AR * np.sum(n_odd * A ** 2)
        return CL, CDi_k, A
    tw = np.array([twist_fn(e) for e in eta])
    CL0, _, _ = solve(tw)                       # 付け根迎角 0(ねじりだけ)
    CL1, CDi1, A1 = solve(np.ones(N))           # ねじりなし・迎角 1 rad
    CLa = CL1
    aL0 = -CL0 / CLa
    e = A1[0] ** 2 / np.sum(n_odd * A1 ** 2)
    return dict(CLa=CLa, aL0_twist=aL0, e=e, S=S, AR=AR, mac=mac)


# =====================================================================
#  抗力
# =====================================================================
def cd_camber_plate(cl, re, cl_md=0.60):
    """低 Re キャンバー薄板(4〜5 %)の断面抗力。Schmitz・Laitone の測定値の傾向に合わせた経験式。
    cd_min ≈ 0.024 (Re 3 万)、cl が最小抗力点から離れると 2 乗で増える。"""
    cd0 = 0.024 * (re / 3.0e4) ** -0.35
    return cd0 + 0.035 * (cl - cl_md) ** 2


def cd_flat_plate(cl, re):
    return 2.66 / math.sqrt(re) * 1.25 + 0.06 * cl ** 2


def fuselage_cd_area(V, wet_mm2, length_mm, dmax_mm):
    """胴体の D/q [m^2]。摩擦は遷移を考えて層流と乱流の中間(層流 × 1.4)"""
    re = V * length_mm / 1000 / NU
    cf = 1.328 / math.sqrt(re) * 1.4
    fr = length_mm / dmax_mm
    ff = 1 + 60 / fr ** 3 + 0.0025 * fr
    return cf * ff * wet_mm2 * 1e-6


# =====================================================================
#  プロペラ(翼素運動量理論)
# =====================================================================
def prop_chord(rr):
    """羽根の翼弦分布 [mm](rr = r/R)。根元から r/R=0.55 で最大、翼端へ丸く絞る(零戦風のパドル形)"""
    cr, cm, ct = P.PROP_CHORD_ROOT, P.PROP_CHORD_MAX, P.PROP_CHORD_TIP
    if rr < 0.55:
        u = (rr - 0.12) / (0.55 - 0.12)
        u = min(max(u, 0), 1)
        return cr + (cm - cr) * math.sin(u * math.pi / 2)
    u = (rr - 0.55) / 0.45
    return max(ct * 0.3, cm * math.sqrt(max(0.0, 1 - u ** 2.4)) * (1 - 0.25 * u))


def prop_beta(r_mm, pitch=None):
    pitch = P.PROP_PITCH if pitch is None else pitch
    return math.atan(pitch / (2 * math.pi * r_mm))


class Prop:
    def __init__(self, Dmm=None, pitch=None, blades=None, chord_scale=1.0):
        self.D = (Dmm or P.PROP_D) / 1000
        self.pitch = pitch or P.PROP_PITCH
        self.B = blades or P.PROP_BLADES
        self.R = self.D / 2
        n = 24
        self.rr = 0.15 + (1 - 0.15) * (np.arange(n) + 0.5) / n
        self.dr = (1 - 0.15) / n * self.R
        self.r = self.rr * self.R
        # 翼弦は直径に比例させる(PROP_D 基準の形を相似に)
        k = (Dmm or P.PROP_D) / P.PROP_D * chord_scale
        self.c = np.array([prop_chord(x) for x in self.rr]) * k / 1000
        self.beta = np.array([prop_beta(x * 1000, self.pitch) for x in self.r])
        self.aL0, _ = thin_airfoil(P.PROP_CAMBER, 0.5)
        self.a0 = 2 * math.pi * 0.85

    def section(self, alpha, re):
        """羽根断面(キャンバー薄板)の cl, cd(配列)。失速後は cl 頭打ち + 抗力増"""
        cl = self.a0 * (alpha - self.aL0)
        cl_max = 1.05
        stalled = cl > cl_max
        cl = np.clip(cl, -0.6, cl_max)
        cd = 0.035 * (np.maximum(re, 3e3) / 3.0e4) ** -0.4 + 0.03 * (cl - 0.5) ** 2
        cd = cd + np.where(stalled, 0.6 * np.sin(np.abs(alpha - (cl_max / self.a0 + self.aL0))) ** 2 + 0.05, 0.0)
        return cl, cd

    def blade_area(self):
        return float(np.sum(self.c * self.dr) * self.B)      # m^2

    def stopped_drag(self, V):
        """止まった羽根(ピッチ角 ~35°)の抗力 [N]。CD 0.55(羽根の面積基準)"""
        return 0.5 * RHO * V * V * CD_STOPPED_PROP * self.blade_area()

    def _perf_bem(self, V, n, iters=40):
        """翼素運動量理論(要素ごとに誘導速度 vi・回転誘導 a' を反復)。V=0 の静止推力も同じ式で扱う"""
        if n <= 0:
            return -self.stopped_drag(V), 0.0
        Om = 2 * math.pi * n
        r, c, beta, dr = self.r, self.c, self.beta, self.dr
        vi = np.full_like(r, 0.5)
        ap = np.zeros_like(r)
        for _ in range(iters):
            va = V + vi
            vt = Om * r * (1 - ap)
            phi = np.arctan2(va, vt)
            f = self.B / 2 * (self.R - r) / (r * np.maximum(np.sin(phi), 1e-3))
            F = np.maximum(2 / math.pi * np.arccos(np.minimum(1.0, np.exp(-f))), 0.05)
            W = np.hypot(va, vt)
            cl, cd = self.section(beta - phi, W * c / NU)
            ct = cl * np.cos(phi) - cd * np.sin(phi)
            cq = cl * np.sin(phi) + cd * np.cos(phi)
            dT = 0.5 * RHO * W * W * c * ct * self.B * dr
            dQ = 0.5 * RHO * W * W * c * cq * self.B * r * dr
            K = dT / (4 * math.pi * r * RHO * F * dr)
            K = np.maximum(K, -0.2 * V * V)
            vi_new = (-V + np.sqrt(V * V + 4 * K)) / 2
            ap_new = dQ / (4 * math.pi * r ** 3 * RHO * np.maximum(va, 0.05) * Om * F * dr)
            vi = 0.5 * vi + 0.5 * vi_new
            ap = 0.5 * ap + 0.5 * np.clip(ap_new, 0, 0.3)
        return float(dT.sum()), float(dQ.sum())

    def _table(self):
        if not hasattr(self, '_tab'):
            Vg = np.arange(0.0, 16.01, 1.0)
            ng = np.arange(0.0, 220.01, 5.0)
            T = np.zeros((len(Vg), len(ng)))
            Q = np.zeros_like(T)
            for i, V in enumerate(Vg):
                for j, n in enumerate(ng):
                    T[i, j], Q[i, j] = self._perf_bem(V, n)
            self._tab = (Vg, ng, T, Q)
        return self._tab

    def perf(self, V, n):
        """前進速度 V [m/s]、回転数 n [rev/s] -> 推力 T [N]、トルク Q [N·m](表の双一次補間)"""
        Vg, ng, T, Q = self._table()
        V = min(max(V, Vg[0]), Vg[-1])
        n = min(max(n, ng[0]), ng[-1])
        i = min(int(V // (Vg[1] - Vg[0])), len(Vg) - 2)
        j = min(int(n // (ng[1] - ng[0])), len(ng) - 2)
        u = (V - Vg[i]) / (Vg[1] - Vg[0])
        v = (n - ng[j]) / (ng[1] - ng[0])

        def bl(A):
            return (A[i, j] * (1 - u) * (1 - v) + A[i + 1, j] * u * (1 - v)
                    + A[i, j + 1] * (1 - u) * v + A[i + 1, j + 1] * u * v)
        return bl(T), bl(Q)

    def n_for_torque(self, V, Qm):
        """トルク Qm を吸収する回転数(Q は n について単調増加)"""
        Vg, ng, T, Q = self._table()
        V = min(max(V, Vg[0]), Vg[-1])
        i = min(int(V // (Vg[1] - Vg[0])), len(Vg) - 2)
        u = (V - Vg[i]) / (Vg[1] - Vg[0])
        Qrow = Q[i] * (1 - u) + Q[i + 1] * u
        Qrow = np.maximum.accumulate(Qrow)
        return float(np.interp(Qm, Qrow, ng))

    def mass_g(self):
        """羽根体積の概算(翼弦 x 厚み)+ ハブ"""
        t = P.PROP_T_ROOT + (P.PROP_T_TIP - P.PROP_T_ROOT) * (self.rr - 0.15) / 0.85
        vol = np.sum(self.c * 1000 * t * self.dr * 1000) * self.B * 0.8
        hub = math.pi * (P.PROP_HUB_D / 2) ** 2 * P.PROP_HUB_L * 0.45
        return (vol + hub) / 1000 * P.MAT_DENSITY


# =====================================================================
#  ゴム
# =====================================================================
def f_torque(x):
    return 0.32 * math.tanh(x / 0.15) + 0.68 * x ** 6


F_INT = 0.32 * 0.15 * math.log(math.cosh(1 / 0.15)) + 0.68 / 7   # ∫0^1 f


def f_energy(x):
    return 0.32 * 0.15 * math.log(math.cosh(x / 0.15)) + 0.68 * x ** 7 / 7


class Rubber:
    def __init__(self, strands=None, length=None, width=None, thick=None):
        self.n = strands or P.RUBBER_STRANDS
        self.L = length or P.RUBBER_LOOP_LEN
        self.w = width or P.RUBBER_WIDTH
        self.t = thick or P.RUBBER_THICK
        self.A = self.n * self.w * self.t                        # mm^2
        self.mass = self.A * self.L * P.RUBBER_DENSITY / 1000    # g
        self.N_max = P.RUBBER_K_TURNS * self.L / math.sqrt(self.A)
        self.E_max = P.RUBBER_E_MAX * self.mass / 1000          # J
        self.Q_max = self.E_max / (2 * math.pi * self.N_max * F_INT)   # N·m
        self.N_wind = P.WIND_FRACTION * self.N_max
        self.E_wind = self.E_max * f_energy(P.WIND_FRACTION) / F_INT

    def torque(self, N_left):
        return self.Q_max * f_torque(max(N_left, 0) / self.N_max)

    def tension(self, Q):
        """トルク Q [N·m] のときのゴムの張力 [N](経験的に Q / (0.35 x 束の半径) / 4)"""
        r_b = math.sqrt(self.A / math.pi) / 1000
        return Q / (0.35 * r_b) / 4

    def hub_friction(self):
        """ハブの当たり面の摩擦で失うトルクの割合(張力がトルクに比例するので一定)"""
        return P.HUB_MU * hub_contact_r() / 1000 * self.tension(1.0)

    def describe(self):
        return (f'{self.n} 本どり {self.w:.2f} x {self.t:.2f} mm、長さ {self.L:.0f} mm、'
                f'質量 {self.mass:.2f} g')


def PT_fus_half_width(x):
    """胴体の半幅 mm(params の断面表から。parts.py を読み込まずに済ませる)"""
    st = np.array(P.FUS_STATIONS)
    return float(geom.pchip(st[:, 0], st[:, 1])(x))


def hub_contact_r():
    """ハブの穴の底とボス先端の当たり面の平均半径 mm(ゴム穴の縁から面取りの始まりまで)"""
    return (P.RUBBER_BORE_D / 2 + D['PLUG_BOSS_D'] / 2 - P.PLUG_BOSS_TIP_CH) / 2


# =====================================================================
#  重量・重心
# =====================================================================
def hardware(rub):
    """市販部品・異素材(名前: 質量 g, x, z)"""
    hw = {}
    hw['wing_screws (M2x10 ナイロン x2)'] = (0.09, sum(D['SCREW_X']) / 2, -16.0)
    hw['ht_screw (M2x20 ナイロン) + シリコンチューブ'] = (0.10, P.HT_SCREW_X, 4.0)
    hw['rubber_motor'] = (rub.mass, (D['RUBBER_FRONT_X'] + P.MOTOR_PEG_X) / 2, P.MOTOR_PEG_Z / 2)
    hw['glue・塗装なし(接着剤)'] = (0.15, 90.0, -8.0)
    return hw


def load_mass(rub):
    path = os.path.join(HERE, 'out', 'mass_properties.json')
    source = 'ESTIMATE(手計算)'
    parts = {k: v for k, v in ESTIMATE.items()}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            mp = json.load(f)
        parts = {k: (v['mass_g'], v['cg'][0], v['cg'][2]) for k, v in mp['parts'].items()}
        source = 'CAD 実形状(out/mass_properties.json)'
    return parts, hardware(rub), source


# =====================================================================
#  まとめて計算
# =====================================================================
def analyze(rub=None, prop=None, verbose=True, ballast_override=None, prop_mass_delta=0.0):
    rub = rub or Rubber()
    prop = prop or Prop()
    R = {}
    # ---- 平面形 ----
    wpf = lambda e: geom.wing_planform(e, P)
    hpf = lambda e: geom.ht_planform(e, P)
    S, mac, x_mac, y_mac = geom.area_mac(wpf, P.WING_SPAN / 2)
    St, mact, x_mact, _ = geom.area_mac(hpf, P.HT_SPAN / 2)
    AR = P.WING_SPAN ** 2 / S
    ARt = P.HT_SPAN ** 2 / St
    # 垂直尾翼(台形 + 丸め の近似: 付け根・翼端の平均 x 高さ)
    Sv = ((P.VT_ROOT_X1 - P.VT_ROOT_X0) + (P.VT_TIP_X1 - P.VT_TIP_X0)) / 2 * P.VT_HEIGHT \
        - (4 - math.pi) / 4 * P.VT_TIP_R ** 2 * 2
    x_vt_ac = (P.VT_ROOT_X0 + P.VT_TIP_X0) / 2 + 0.25 * ((P.VT_ROOT_X1 - P.VT_ROOT_X0) + (P.VT_TIP_X1 - P.VT_TIP_X0)) / 2
    R.update(S=S, mac=mac, x_mac=x_mac, y_mac=y_mac, AR=AR, St=St, mact=mact, x_mact=x_mact, ARt=ARt, Sv=Sv)

    # ---- 翼型・揚力線 ----
    aL0_2d, cm4 = thin_airfoil(P.WING_CAMBER, P.WING_CAMBER_POS)
    a0 = 2 * math.pi * 0.90
    eta0 = P.WING_ROOT_Y / (P.WING_SPAN / 2)
    wo = math.radians(P.WING_WASHOUT_DEG)
    tw = lambda e: -wo * min(max((e - eta0) / (1 - eta0), 0), 1)
    LL = lifting_line(wpf, P.WING_SPAN / 2, a0, tw)
    LLt = lifting_line(hpf, P.HT_SPAN / 2, a0, lambda e: 0.0)
    CLa = LL['CLa']
    CLat = LLt['CLa']
    aL0w = aL0_2d + LL['aL0_twist']               # 付け根翼弦基準のゼロ揚力角
    R.update(aL0_2d=aL0_2d, cm4=cm4, CLa=CLa, CLat=CLat, e=LL['e'], et=LLt['e'], aL0w=aL0w)

    # ---- 重量・重心 ----
    parts, hw, source = load_mass(rub)
    mp_path = os.path.join(HERE, 'out', 'mass_properties.json')
    if os.path.exists(mp_path):
        with open(mp_path, encoding='utf-8') as f:
            R['hook_seat'] = json.load(f).get('launch_hook_seat', [D['LAUNCH_HOOK_X'], 0.0, -14.6])
    items = dict(parts)
    items.update(hw)
    if prop_mass_delta and 'propeller' in items:
        mpr, xpr, zpr = items['propeller']
        items['propeller'] = (mpr + prop_mass_delta, xpr, zpr)
    m0 = sum(v[0] for v in items.values())
    xm0 = sum(v[0] * v[1] for v in items.values())
    zm0 = sum(v[0] * v[2] for v in items.values())

    # ---- 中立点 ----
    h_acw = (x_mac + 0.25 * mac)                  # 主翼空力中心 x [mm]
    x_act = x_mact + 0.25 * mact
    lt = x_act - h_acw
    Vh_ac = St * lt / (S * mac)
    deda = 2 * CLa / (math.pi * AR) * 0.85        # 尾翼が主翼より上にあるぶん少し小さく
    eta_t = 0.90
    # 胴体の不安定化(Raymer: dCm/dα = K_f W^2 L / (c S) [1/deg])
    wf = 2 * 13.6
    Lf = P.FUS_LEN
    pos = (h_acw) / Lf * 100
    Kf = 0.0045 + 0.00025 * pos                   # 図の読み取り近似(25 %: 0.011、35 %: 0.013)
    dCm_fus = Kf * wf ** 2 * Lf / (mac * S) * 57.3
    x_np = h_acw + mac * (eta_t * Vh_ac * CLat / CLa * (1 - deda) - dCm_fus / CLa)
    R.update(h_acw=h_acw, x_act=x_act, lt=lt, Vh=Vh_ac, deda=deda, dCm_fus=dCm_fus, x_np=x_np)

    # ---- 重心とおもり ----
    x_cg_target = x_np - P.STATIC_MARGIN * mac
    if ballast_override is not None:
        mb = ballast_override
    else:
        mb = max(0.0, (x_cg_target * m0 - xm0) / (P.BALLAST_X - x_cg_target))
    m = m0 + mb
    x_cg = (xm0 + mb * P.BALLAST_X) / m
    z_cg = (zm0 + mb * 0.0) / m
    sm = (x_np - x_cg) / mac
    lv = x_vt_ac - x_cg
    Vv = Sv * lv / (S * P.WING_SPAN)
    Vh_cg = St * (x_act - x_cg) / (S * mac)
    R.update(items=items, source=source, m0=m0, ballast=mb, mass=m, x_cg=x_cg, z_cg=z_cg, sm=sm,
             x_cg_target=x_cg_target, Vv=Vv, Vh_cg=Vh_cg, lv=lv,
             cg_frac_mac=(x_cg - x_mac) / mac)

    # ---- トリム・抗力極曲線 ----
    W = m / 1000 * G
    Sm = S * 1e-6
    wet_fus = 13500.0                             # mm^2(CAD があればその表面積で置き換え)
    mp_path = os.path.join(HERE, 'out', 'mass_properties.json')
    if os.path.exists(mp_path):
        with open(mp_path, encoding='utf-8') as f:
            wet_fus = json.load(f).get('fuselage_wetted_mm2', wet_fus)

    def polar(CL, prop_state='stopped'):
        V = math.sqrt(2 * W / (RHO * Sm * CL))
        re = V * mac / 1000 / NU
        ret = V * mact / 1000 / NU
        # トリムに要る尾翼揚力: Cm_cg = cm4 + CL (x_cg - h_acw)/mac + ΔCm_fus α_b - eta Vh CLt = 0
        # (胴体の Munk モーメントは胴体軸の迎角 α_b に比例。sim6dof.py の検証で追加)
        a_b_cl = CL / CLa - math.radians(P.WING_INCIDENCE_DEG) + aL0w
        CLt = (cm4 + CL * (x_cg - h_acw) / mac + dCm_fus * a_b_cl) / (eta_t * Vh_cg)
        cdp_w = cd_camber_plate(CL, re)
        cdi_w = CL ** 2 / (math.pi * LL['e'] * E_FACTOR * AR)
        cdt = (cd_flat_plate(CLt, ret) + CLt ** 2 / (math.pi * LLt['e'] * ARt)) * St / S
        cdv = cd_flat_plate(0, V * 30 / 1000 / NU) * Sv / S
        cdf = fuselage_cd_area(V, wet_fus, Lf, 28.0) / Sm
        if prop_state == 'stopped':
            cdp = CD_STOPPED_PROP * prop.blade_area() / Sm     # 停止した羽根の抗力
        else:
            cdp = 0.0
        cd_misc = 0.004                           # フック・キャノピー段差・すきま・干渉
        CD = cdp_w + cdi_w + cdt + cdv + cdf + cdp + cd_misc
        CLtot = CL + eta_t * CLt * St / S
        return dict(CL=CL, V=V, re=re, CD=CD, LD=CLtot / CD, sink=V * CD / CLtot, CLt=CLt,
                    parts=dict(profile=cdp_w, induced=cdi_w, h_tail=cdt, v_tail=cdv,
                               fuselage=cdf, prop=cdp, misc=cd_misc))
    cls = np.linspace(0.30, 1.00, 36)
    # フリーホイールがないので、ゴムがほどけた後はプロペラが止まったまま滑空する
    pol = [polar(c, 'stopped') for c in cls]
    best = max(pol, key=lambda p: p['LD'])
    minsink = min(pol, key=lambda p: p['sink'])
    CL_trim = P.GLIDE_CL                          # 設計トリム CL
    trim = polar(CL_trim, 'stopped')
    # 尾翼取付角: 機体迎角 α_b で 主翼 CL = CLa (α_b + i_w - aL0w)
    i_w = math.radians(P.WING_INCIDENCE_DEG)
    a_b = CL_trim / CLa - i_w + aL0w
    eps = 2 * CL_trim / (math.pi * AR) * 0.85
    i_t = trim['CLt'] / CLat - a_b + eps
    R.update(polar=pol, best=best, minsink=minsink, trim=trim, CL_trim=CL_trim,
             alpha_body=a_b, i_t=i_t, W=W, wet_fus=wet_fus)

    # ---- ゴム動力・プロペラ ----
    R['rubber'] = rub
    R['prop'] = prop
    R['powered'] = powered_flight(rub, prop, m, S, polar, CL_trim)
    R['static'] = prop.perf(0.0, prop.n_for_torque(0.0, rub.torque(rub.N_wind)))
    R['struct'] = structure(R, rub)
    return R


def powered_flight(rub, prop, m_g, S_mm2, polar, CL, h0=1.5, dt=0.05):
    """定常上昇の連続として動力飛行を積分。戻り値: 時系列と要約"""
    W = m_g / 1000 * G
    Sm = S_mm2 * 1e-6
    N = rub.N_wind
    t = h = x = 0.0
    E_shaft = E_thrust = 0.0
    hist = []
    pol0 = polar(CL, 'free')
    k_fric = rub.hub_friction()
    while N > 0.5 and t < 120:
        Qm = rub.torque(N) * (1 - k_fric)          # ハブの当たり面の摩擦を引いたトルク

        def resid(gam):
            V = math.sqrt(2 * W * math.cos(gam) / (RHO * Sm * CL))
            n = prop.n_for_torque(V, Qm)
            T, _ = prop.perf(V, n)
            Dr = 0.5 * RHO * V * V * Sm * pol0['CD']
            return T - Dr - W * math.sin(gam), V, n, T
        lo, hi = math.radians(-40), math.radians(75)
        if resid(hi)[0] > 0:
            gam = hi
        elif resid(lo)[0] < 0:
            gam = lo
        else:
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if resid(mid)[0] > 0:
                    lo = mid
                else:
                    hi = mid
            gam = 0.5 * (lo + hi)
        _, V, n, T = resid(gam)
        hist.append((t, N, Qm, n, V, math.degrees(gam), T, h + h0, x))
        E_shaft += 2 * math.pi * n * Qm * dt
        E_thrust += T * V * dt
        N -= n * dt
        h += V * math.sin(gam) * dt
        x += V * math.cos(gam) * dt
        t += dt
    hist = np.array(hist)
    return dict(hist=hist, t_run=t, h_end=h + h0, x_end=x, E_shaft=E_shaft, E_thrust=E_thrust, k_fric=k_fric,
                eta=E_thrust / max(E_shaft, 1e-9), h0=h0,
                gam_max=float(hist[:, 5].max()), T_max=float(hist[:, 6].max()),
                n_max=float(hist[:, 3].max()))


# =====================================================================
#  強度
# =====================================================================
def wing_moment_fn(L_half, b2):
    """楕円揚力分布(片翼の揚力 L_half [N]、半幅 b2 [mm])の曲げモーメント M(y) [N·mm]"""
    t = np.linspace(0.0, b2, 2001)
    l = np.sqrt(np.clip(1 - (t / b2) ** 2, 0, None))
    l *= L_half / np.trapezoid(l, t)

    def M(y):
        m = t >= y
        return float(np.trapezoid(l[m] * (t[m] - y), t[m]))
    return M


def spar_section_c_over_I(w, h):
    """桁の台形断面(下面の幅 w、深さ h、前縁側 SPAR_CHAMFER の斜面)の 下端までの距離 / 断面二次モーメント [1/mm³]"""
    ys = np.linspace(0.0, h, 400)
    width = w + P.SPAR_CHAMFER * (h - ys)          # y = 0 が下端
    A = np.trapezoid(width, ys)
    yc = np.trapezoid(width * ys, ys) / A
    I = np.trapezoid(width * (ys - yc) ** 2, ys)
    return yc / I


def structure(R, rub):
    s = {}
    W = R['W']
    n_load = 8.0                                  # 射出直後の引き起こし・着地を見込んだ荷重倍数
    # 主翼付け根曲げ(楕円荷重: 片翼揚力の作用点 = 4b/(3π))
    b2 = P.WING_SPAN / 2
    M_of = wing_moment_fn(n_load * W / 2, b2)                      # 中心から y mm での曲げモーメント N·mm
    s0 = D['S_ROOT']
    s['wing_root_moment_Nmm'] = M_of(0.0)
    # ジョイナー(付け根面で全モーメントを受ける。曲げは深さ方向)
    M_j = M_of(s0)
    s['joiner_stress_MPa'] = M_j / (P.JOINER_W * P.JOINER_H ** 2 / 6)
    # 主桁(翼板を無視した台形断面だけで受けるとした安全側の値)。ジョイナーの穴の先から先端まで
    s1 = s0 + P.JOINER_IN_WING + 5.0
    worst, at = 0.0, s1
    for y in np.linspace(s1, P.SPAR_END_S, 40):
        u = (y - s1) / (P.SPAR_END_S - s1)
        h = P.SPAR_H_ROOT + (P.SPAR_H_TIP - P.SPAR_H_ROOT) * u
        w_ = P.SPAR_W_ROOT + (P.SPAR_W_TIP - P.SPAR_W_ROOT) * u
        sig = M_of(y) * spar_section_c_over_I(w_, h)
        if sig > worst:
            worst, at = sig, y
    s['spar_stress_MPa'], s['spar_stress_at'] = worst, at
    # 差込部の面圧(ジョイナーが wing_center の穴の中で、差込長さの 2/3 の偶力で支える)
    F = M_j / (P.SPAR_SOCKET_LEN * 2 / 3)
    s['socket_bearing_MPa'] = F / (P.JOINER_W * 3.0)              # 投影面積: 幅 x 有効長 3 mm
    # ゴムの張力(巻き上げ時。経験的に 最大トルク / (0.35 x モーター束の半径) 程度)
    Qmax = rub.Q_max
    T_motor = rub.tension(Qmax)
    s['motor_tension_N'] = T_motor
    # ゴム掛けバー(ハブ前部の左右の溝で両端支持、中央に張力)。断面は 幅 W x 奥行き H の長円 ≒ 長方形の 0.85 倍
    r_sp = P.PROP_HUB_D / 2 - P.PROP_SPINNER_T - P.FIT
    span = P.RUBBER_BORE_D / 2 + 0.3 + r_sp                   # 左右の溝の中心間
    Zb = 0.85 * P.PROP_BAR_W * P.PROP_BAR_H ** 2 / 6 * 1e-9
    s['bar_stress_MPa'] = (T_motor * span / 4 / 1000) / Zb / 1e6
    r_i, r_o = P.RUBBER_BORE_D / 2, D['PLUG_BOSS_D'] / 2 - P.PLUG_BOSS_TIP_CH
    s['hub_face_MPa'] = T_motor / (math.pi * (r_o ** 2 - r_i ** 2))
    s['hub_fric'] = rub.hub_friction()
    peg_span = 2 * PT_fus_half_width(P.MOTOR_PEG_X)  # 左右の胴体の穴の間(ハッチのフランジの支えは見込まない)
    Mp = T_motor * peg_span / 4 / 1000
    s['peg_stress_MPa'] = Mp / (math.pi * (P.MOTOR_PEG_D / 1000) ** 3 / 32) / 1e6
    s['peg_bearing_MPa'] = (T_motor / 2) / ((P.FUS_T_REAR + P.MOTOR_PEG_PAD_T) * P.MOTOR_PEG_D)
    # 射出フック(スリングの張力 15 N、根元曲げ)
    Fs = 15.0
    Mh = Fs * P.LAUNCH_HOOK_DROP
    Zh = P.LAUNCH_HOOK_W * P.LAUNCH_HOOK_LEN ** 2 / 6
    s['hook_stress_MPa'] = Mh / Zh
    s['resin_allow_MPa'] = P.MAT_ALLOW
    # プロペラ羽根付け根の遠心応力(最大回転数)
    n = R['powered']['n_max']
    prop = R['prop']
    m_blade = R['items'].get('propeller', (prop.mass_g(), 0, 0))[0] * 0.4 / 1000   # 片側羽根 [kg]
    r_cg = 0.45 * prop.R
    Fc = m_blade * r_cg * (2 * math.pi * n) ** 2
    A_root = P.PROP_CHORD_ROOT * P.PROP_T_ROOT * 0.7 * 1.6     # 根元の補強(ハブ側で 1.6 倍幅)
    s['prop_centrifugal_N'] = Fc
    s['prop_root_stress_MPa'] = Fc / A_root
    s['n_load'] = n_load
    return s


# =====================================================================
#  出力
# =====================================================================
def report(R):
    L = []
    w = L.append
    rub, prop, pw = R['rubber'], R['prop'], R['powered']
    w('# 空力・重量・動力 計算結果(aero.py が自動生成)\n')
    w(f'重量の出典: **{R["source"]}**  PLA 密度 {P.MAT_DENSITY} g/cm³(中実として計算)\n')
    w('## 1. 主要寸法\n')
    w('| 項目 | 値 | 根拠 |\n|---|---|---|')
    x_front = -(P.derived()['PROP_S'] + P.PROP_HUB_L / 2 + P.PROP_SPINNER_L - P.PROP_HUB_SPIGOT)
    mp_path = os.path.join(HERE, 'out', 'mass_properties.json')
    if os.path.exists(mp_path):
        with open(mp_path, encoding='utf-8') as f:
            x_front = json.load(f)['parts']['spinner']['bbox'][0]
    w(f'| 全長 | {P.FUS_LEN - x_front:.0f} mm(胴体 {P.FUS_LEN:.0f} + プロペラ・スピナー {-x_front:.1f}) | CAD |')
    w(f'| 全幅 | {P.WING_SPAN:.0f} mm | 確定条件 |')
    w(f'| 主翼面積 S | {R["S"] / 100:.1f} cm² | 平面形を数値積分(投影) |')
    w(f'| 付け根翼弦 / テーパー端翼弦 | {P.WING_ROOT_CHORD:.0f} / {P.WING_ROOT_CHORD * P.WING_TAPER:.1f} mm | 楕円翼端は {P.WING_ETA_TIP * 150:.0f} mm から |')
    w(f'| 平均空力翼弦 MAC | {R["mac"]:.1f} mm(前縁 x = {R["x_mac"]:.1f}、y = {R["y_mac"]:.1f}) | ∫c²dy / S |')
    w(f'| アスペクト比 | {R["AR"]:.2f} | b²/S |')
    w(f'| 水平尾翼面積 / AR | {R["St"] / 100:.1f} cm² / {R["ARt"]:.2f} | |')
    w(f'| 垂直尾翼面積 | {R["Sv"] / 100:.1f} cm² | 胴体上部のみ |')
    w(f'| 主翼 Re(トリム) | {R["trim"]["re"]:.0f} | V·MAC/ν |')
    w('')
    w('## 2. 重量見積もり\n')
    w('| 部品 | 質量 g | 重心 x mm |\n|---|---|---|')
    for k, (mg, x, z) in R['items'].items():
        w(f'| {k} | {mg:.2f} | {x:.1f} |')
    w(f'| おもり(ノーズプラグ x={P.BALLAST_X:.0f}) | {R["ballast"]:.2f} | {P.BALLAST_X:.1f} |')
    w(f'| **合計** | **{R["mass"]:.1f}** | **{R["x_cg"]:.1f}** |')
    w('')
    w(f'- 翼面荷重 **{R["mass"] / (R["S"] / 1e4):.1f} g/dm²**(= {R["W"] / (R["S"] * 1e-6):.2f} N/m²)')
    w(f'- 重心 x = {R["x_cg"]:.1f} mm = MAC の **{R["cg_frac_mac"] * 100:.1f} %**、z = {R["z_cg"]:.1f} mm')
    w('')
    w('## 3. 安定性\n')
    w('| 項目 | 値 | 根拠 |\n|---|---|---|')
    w(f'| 主翼揚力傾斜 CLα | {R["CLa"]:.2f} /rad | 揚力線理論(a0 = 0.9·2π) |')
    w(f'| スパン効率 e | {R["e"] * E_FACTOR:.3f} | 揚力線理論 {R["e"]:.3f} x 補正 {E_FACTOR}(胴体干渉・低 Re) |')
    w(f'| 翼型ゼロ揚力角 / Cm_ac | {math.degrees(R["aL0_2d"]):.2f}° / {R["cm4"]:.3f} | 薄翼理論(キャンバー {P.WING_CAMBER * 100:.1f} %) |')
    w(f'| 主翼空力中心 x | {R["h_acw"]:.1f} mm | MAC の 25 % |')
    w(f'| 尾翼腕長(空力中心間) | {R["lt"]:.1f} mm | |')
    w(f'| 水平尾翼容積比 Vh | {R["Vh"]:.3f}(重心基準 {R["Vh_cg"]:.3f}) | St·lt/(S·MAC) |')
    w(f'| 垂直尾翼容積比 Vv | {R["Vv"]:.4f} | Sv·lv/(S·b) |')
    w(f'| 吹き下ろし dε/dα | {R["deda"]:.3f} | 2CLα/(πAR) x 0.85 |')
    w(f'| 胴体の不安定化 ΔCmα | +{R["dCm_fus"]:.3f} /rad | Raymer K_f |')
    w(f'| 中立点 x_np | {R["x_np"]:.1f} mm(MAC の {(R["x_np"] - R["x_mac"]) / R["mac"] * 100:.1f} %) | |')
    w(f'| 静安定余裕 | {R["sm"] * 100:.1f} %(目標 {P.STATIC_MARGIN * 100:.0f} %) | (x_np - x_cg)/MAC |')
    w('')
    t = R['trim']
    w('## 4. 滑空性能(動力終了後。フリーホイールがないのでプロペラは止まる)\n')
    w('| 項目 | 値 |\n|---|---|')
    w(f'| 設計トリム CL | {R["CL_trim"]:.2f} |')
    w(f'| 滑空速度 | **{t["V"]:.2f} m/s** |')
    w(f'| 滑空比 L/D | **{t["LD"]:.1f}**(沈下速度 {t["sink"]:.2f} m/s) |')
    w(f'| 最良滑空比 | {R["best"]["LD"]:.1f}(CL {R["best"]["CL"]:.2f}、{R["best"]["V"]:.2f} m/s) |')
    w(f'| 最小沈下 | {R["minsink"]["sink"]:.2f} m/s(CL {R["minsink"]["CL"]:.2f}、{R["minsink"]["V"]:.2f} m/s) |')
    w(f'| 機体迎角(推力線) | {math.degrees(R["alpha_body"]):.2f}° |')
    w(f'| 必要な水平尾翼取付角 | **{math.degrees(R["i_t"]):.2f}°**(尾翼 CL {t["CLt"]:.3f}) |')
    w('')
    w('抗力の内訳(トリム CL):\n')
    w('| 成分 | CD | 割合 |\n|---|---|---|')
    for k, v in t['parts'].items():
        w(f'| {k} | {v:.4f} | {v / t["CD"] * 100:.0f} % |')
    w(f'| 合計 | {t["CD"]:.4f} | |')
    w('')
    w('## 5. ゴム動力とプロペラ\n')
    w(f'- ゴム: {rub.describe()}、断面積 {rub.A:.2f} mm²')
    w(f'- 最大巻数 N_max = {P.RUBBER_K_TURNS} x {rub.L:.0f} / √{rub.A:.2f} = **{rub.N_max:.0f} 回**、'
      f'運用 {P.WIND_FRACTION * 100:.0f} % = **{rub.N_wind:.0f} 回**')
    w(f'- 蓄積エネルギー: 最大 {rub.E_max:.2f} J、運用巻数で **{rub.E_wind:.2f} J**'
      f'(e_max = {P.RUBBER_E_MAX:.0f} J/kg と仮定)')
    w(f'- トルク: 最大 {rub.Q_max * 1000:.2f} N·mm、運用巻数の初期 {rub.torque(rub.N_wind) * 1000:.2f} N·mm、'
      f'中盤(残り 40 %) {rub.torque(0.4 * rub.N_max) * 1000:.2f} N·mm')
    m_prop = R['items'].get('propeller', (prop.mass_g(), 0, 0))[0]
    w(f'- プロペラ: {prop.B} 枚、直径 {prop.D * 1000:.0f} mm、ピッチ {prop.pitch:.0f} mm(P/D {prop.pitch / prop.D / 1000:.2f})、'
      f'質量 {m_prop:.2f} g')
    Ts, Qs = R['static']
    w(f'- ハブの当たり面の摩擦: μ {P.HUB_MU} x 平均半径 {hub_contact_r():.2f} mm x 張力 → '
      f'**トルクの {rub.hub_friction() * 100:.0f} % を失う**(以下の動力計算に含む)')
    w(f'- 静止推力(運用巻数の初期トルク): **{Ts * 1000 / G:.1f} gf = {Ts:.3f} N**(機体重量の {Ts / R["W"] * 100:.0f} %)')
    w('')
    w('動力飛行(定常上昇の積分、トリム CL 一定、発射高さ 1.5 m から):\n')
    w('| 項目 | 値 |\n|---|---|')
    w(f'| モーター運転時間 | {pw["t_run"]:.1f} s |')
    w(f'| 最大回転数 | {pw["n_max"]:.0f} rev/s({pw["n_max"] * 60:.0f} rpm) |')
    w(f'| 最大推力 | {pw["T_max"]:.3f} N({pw["T_max"] * 1000 / G:.1f} gf) |')
    w(f'| 最大上昇角 | {pw["gam_max"]:.1f}° |')
    w(f'| 動力終了時の高さ | {pw["h_end"]:.1f} m |')
    w(f'| 動力中の水平距離 | {pw["x_end"]:.1f} m |')
    w(f'| プロペラ平均効率 | {pw["eta"] * 100:.0f} %(推力仕事 {pw["E_thrust"]:.2f} J / 軸仕事 {pw["E_shaft"]:.2f} J) |')
    glide = pw['h_end'] * t['LD']
    w(f'| 滑空距離(終了高さ x L/D) | {glide:.0f} m、{pw["h_end"] / t["sink"]:.1f} s |')
    w(f'| **推定 合計距離 / 時間(無風・直線)** | **{pw["x_end"] + glide:.0f} m / {pw["t_run"] + pw["h_end"] / t["sink"]:.0f} s** |')
    w('')
    w('エネルギー収支:\n')
    E_used = pw['E_shaft']
    Wn = R['W']
    w('| 項目 | J |\n|---|---|')
    w(f'| ゴムの蓄積(運用巻数) | {rub.E_wind:.2f} |')
    w(f'| プロペラ軸へ出た仕事 | {E_used:.2f} |')
    w(f'| ├ プロペラ損失 | {E_used - pw["E_thrust"]:.2f} |')
    w(f'| └ 推力仕事 | {pw["E_thrust"]:.2f} |')
    w(f'| 　├ 位置エネルギー増加 | {Wn * (pw["h_end"] - pw["h0"]):.2f} |')
    w(f'| 　└ 抗力で失った分 | {pw["E_thrust"] - Wn * (pw["h_end"] - pw["h0"]):.2f} |')
    w(f'| ハブの当たり面の摩擦(蓄積 - 軸仕事。時間積分の誤差を含む) | {rub.E_wind - E_used:.2f} |')
    w('')
    w('プロペラ羽根数の比較(ゴム・機体は同じ。質量差は羽根体積から概算):\n')
    w('| 案 | 質量差 g | 静止推力 gf | 運転 s | 終了高さ m | 平均効率 | 滑空 L/D(停止) | 推定距離 m |')
    w('|---|---|---|---|---|---|---|---|')
    for r in R['blade_cmp']:
        w(f'| {r[0]} | {r[1]:+.2f} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.1f} | {r[5] * 100:.0f} % | {r[6]:.1f} | {r[7]:.0f} |')
    w('')
    w('零戦(A6M2 以降)に合わせて **3 枚を採用**。羽根数による差は上の表のとおり。'
      '止まったプロペラの抗力は羽根の面積に比例するので、滑空では羽根の総面積が小さいほど有利。\n')
    w(f'ゴムのヒステリシス(戻りの損失)は e_max = {P.RUBBER_E_MAX:.0f} J/kg を「取り出せるエネルギー」として扱うことで含めている。'
      '動力終了時の速度は滑空速度と同じとして運動エネルギーの変化は無視した。\n')
    w('## 6. 射出(ゴム式パチンコ)\n')
    V0 = t['V']
    m_kg = R['mass'] / 1000
    xh = D['LAUNCH_HOOK_X']
    w('| 項目 | 値 | 根拠 |\n|---|---|---|')
    w(f'| 推奨射出速度 | {1.2 * V0:.1f}〜{1.5 * V0:.1f} m/s | 滑空速度の 1.2〜1.5 倍。速すぎると急上昇→失速・宙返り |')
    w(f'| その運動エネルギー | {0.5 * m_kg * (1.2 * V0) ** 2:.2f}〜{0.5 * m_kg * (1.5 * V0) ** 2:.2f} J | ½mV² |')
    w(f'| 滑空速度を超えた分が高さに変わると | +{((1.2 * V0) ** 2 - V0 ** 2) / (2 * G) * 0.6:.1f}〜{((1.5 * V0) ** 2 - V0 ** 2) / (2 * G) * 0.6:.1f} m | (V0² - V²)/2g x 効率 0.6 |')
    hs = R.get('hook_seat', [xh, 0.0, -14.6])
    ang = math.degrees(math.atan2(R['z_cg'] - hs[2], R['x_cg'] - hs[0]))
    w(f'| 射出フック位置 | 前部胴体の下面 x = {xh:.1f} mm(ゴムの掛かる点は重心の {R["x_cg"] - hs[0]:.0f} mm 前、'
      f'{R["z_cg"] - hs[2]:.0f} mm 下) | 張力の線が重心を通るよう、ゴムは機体軸より約 {ang:.0f}° 下向きに引く。'
      f'重心より前で引くので機体は張力の線にそろい、持ち方が ±3° ずれても安定(sim6dof.py で確認) |')
    w('')
    s = R['struct']
    w(f'## 7. 強度(荷重倍数 {s["n_load"]:.0f} G など)\n')
    w('| 箇所 | 値 | 許容の目安 |\n|---|---|---|')
    w(f'| 主翼付け根曲げ | {s["wing_root_moment_Nmm"]:.1f} N·mm | |')
    w(f'| 主翼ジョイナー {P.JOINER_W:g} x {P.JOINER_H:g} 曲げ(付け根面) | {s["joiner_stress_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| 主桁(台形断面のみ)曲げ 最大(中心から {s["spar_stress_at"]:.0f} mm) | {s["spar_stress_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| 差込部の面圧 | {s["socket_bearing_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| ゴム張力(推定、最大巻数) | {s["motor_tension_N"]:.1f} N | |')
    w(f'| ゴム掛けバー(PLA {P.PROP_BAR_W:g} x {P.PROP_BAR_H:g})曲げ | {s["bar_stress_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| ハブの当たり面の面圧 | {s["hub_face_MPa"]:.2f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| モーターペグ(PLA φ{P.MOTOR_PEG_D:g})曲げ | {s["peg_stress_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| ペグ穴の面圧 | {s["peg_bearing_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| 射出フック根元(15 N) | {s["hook_stress_MPa"]:.1f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w(f'| プロペラ遠心力 / 根元応力 | {s["prop_centrifugal_N"]:.2f} N / {s["prop_root_stress_MPa"]:.2f} MPa | PLA {s["resin_allow_MPa"]:.0f} MPa |')
    w('')
    return '\n'.join(L)


def blade_compare(base):
    """羽根数の比較(採用 3 枚と 2 枚案)。おもりは基準と同じ量で、プロペラの質量差だけ足す"""
    p0 = Prop()
    k2 = 14.0 / P.PROP_CHORD_MAX                 # 2 枚案の翼弦(最大 14 mm)
    cases = [(f'3 枚(採用、翼弦 {P.PROP_CHORD_MAX:g}、P{P.PROP_PITCH:.0f})', p0),
             (f'2 枚・翼弦 14・P{P.PROP_PITCH:.0f}(同じ羽根面積)', Prop(blades=2, chord_scale=k2)),
             (f'2 枚・翼弦 14・P{P.PROP_PITCH + 15:.0f}', Prop(pitch=P.PROP_PITCH + 15, blades=2, chord_scale=k2)),
             (f'3 枚・翼弦 14・P{P.PROP_PITCH + 15:.0f}(2 枚案の羽根を 3 枚)', Prop(pitch=P.PROP_PITCH + 15, blades=3, chord_scale=k2))]
    rows = []
    for name, pr in cases:
        dm = pr.mass_g() - p0.mass_g()
        R = analyze(prop=pr, verbose=False, ballast_override=base['ballast'], prop_mass_delta=dm)
        pw, t = R['powered'], R['trim']
        T0 = pr.perf(0.0, pr.n_for_torque(0.0, base['rubber'].torque(base['rubber'].N_wind)))[0] / G * 1000
        rows.append((name, dm, T0, pw['t_run'], pw['h_end'], pw['eta'], t['LD'],
                     pw['x_end'] + pw['h_end'] * t['LD']))
    return rows


def sweep():
    """ゴムとプロペラの組み合わせ比較(その他の重量は固定)"""
    base = analyze(verbose=False)
    m_other = base['mass'] - base['rubber'].mass - base['ballast']
    rows = []
    for strands in (2, 4):
        for Lr in (220, 260, 300, 340):
            for Dp in (80, 90, 100, 110, 120):
                for pd in (1.0, 1.3, 1.6):
                    rub = Rubber(strands, Lr)
                    prop = Prop(Dp, Dp * pd)
                    R = analyze(rub, prop, verbose=False, ballast_override=base['ballast'])
                    pw = R['powered']
                    t = R['trim']
                    rows.append((strands, Lr, Dp, pd, R['mass'], rub.N_wind, pw['t_run'], pw['gam_max'],
                                 pw['h_end'], pw['eta'], pw['x_end'] + pw['h_end'] * t['LD'],
                                 pw['t_run'] + pw['h_end'] / t['sink']))
    rows.sort(key=lambda r: -r[10])
    print('本数 長さ 直径 P/D  質量g  巻数  運転s 最大上昇角 終了高m 効率  距離m 時間s')
    for r in rows[:25]:
        print(f'{r[0]:3d} {r[1]:5.0f} {r[2]:4.0f} {r[3]:4.1f} {r[4]:6.1f} {r[5]:5.0f} {r[6]:6.1f} {r[7]:7.1f} '
              f'{r[8]:7.1f} {r[9]:5.2f} {r[10]:6.0f} {r[11]:5.0f}')
    return rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', action='store_true')
    a = ap.parse_args()
    if a.sweep:
        sweep()
        return
    R = analyze()
    R['blade_cmp'] = blade_compare(R)
    txt = report(R)
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    with open(os.path.join(HERE, 'out', 'aero_report.md'), 'w', encoding='utf-8') as f:
        f.write(txt)
    print(txt)


if __name__ == '__main__':
    main()
