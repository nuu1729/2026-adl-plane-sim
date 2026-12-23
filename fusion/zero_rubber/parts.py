# -*- coding: utf-8 -*-
"""
零戦型ゴム動力機 部品のソリッド生成(すべて組立状態の座標。単位 mm)

    build_all() -> (parts, hardware)
        parts    : {名前: Manifold}  3D プリンター(FDM・PLA)で作る部品
        hardware : {名前: Manifold}  市販品(主翼固定のナイロンねじ)。表示と干渉確認用

座標系は params.py の説明どおり(X 後ろ、Y 右、Z 上、推力線 Z=0)。
"""
import math

import numpy as np
import manifold3d as m3d

import params as P
import geom
from geom import loft, box, cyl_between, pchip, superellipse, camber, plate_section
import aero

D = P.derived()
G = D['GAMMA']
CG, SG = math.cos(G), math.sin(G)
S0 = D['S_ROOT']
S_TIP = D['S_TIP']
CS = m3d.CrossSection


# =====================================================================
#  胴体の断面
# =====================================================================
_ST = np.array(P.FUS_STATIONS)
_fa = pchip(_ST[:, 0], _ST[:, 1])
_fzt = pchip(_ST[:, 0], _ST[:, 2])
_fzb = pchip(_ST[:, 0], _ST[:, 3])
NSEC = 96


def fus_dims(x):
    return (float(_fa(x)), float(_fzt(x)), float(_fzb(x)),
            float(np.interp(x, _ST[:, 0], _ST[:, 4])), float(np.interp(x, _ST[:, 0], _ST[:, 5])))


def fus_surface_z(x, y, top=False):
    """胴体外面の (x, y) での下面(top=True なら上面)の z。|y| が半幅を超えたら None"""
    a, zt, zb, nt, nb = fus_dims(x)
    if abs(y) >= a:
        return None
    n = nt if top else nb
    b = zt if top else zb
    return b * (1 - abs(y / a) ** n) ** (1 / n)


def offset_ring(p, off):
    """閉じた点列(反時計回り)を各辺の法線方向へ off だけずらす(off > 0 で外側)。
    頂点は隣り合う 2 辺の法線の二等分方向へ動かし(マイター)、どの辺もちょうど off 離れるようにする。

    半軸の長さを off だけ変えた超楕円は等距離の曲線にならず、細長い断面(尾端)では
    肉厚が 0.45 → 0.38 mm まで薄くなってスライサーが外壁を落としていた"""
    if off == 0.0:
        return p
    e = np.roll(p, -1, 0) - p
    n = np.column_stack([e[:, 1], -e[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    n_prev = np.roll(n, 1, 0)
    bis = n + n_prev
    bis /= np.linalg.norm(bis, axis=1)[:, None]
    cos_h = (bis * n).sum(1)
    if off < 0:
        # 内側へずらす量が曲率半径を超えると点列が裏返る
        l = np.linalg.norm(e, axis=1)
        turn = np.arccos(np.clip((n * n_prev).sum(1), -1, 1))
        r_min = float(np.min(0.5 * (l + np.roll(l, 1)) / np.maximum(turn, 1e-9)))
        assert -off < r_min, f'offset {off} exceeds curvature radius {r_min:.2f}'
    return p + bis * (off / cos_h)[:, None]


def fus_ring(x, off=0.0):
    """胴体断面(外形から法線方向に off。off > 0 で外へ)の 3D 点列"""
    a, zt, zb, nt, nb = fus_dims(x)
    p = offset_ring(superellipse(a, zt, zb, nt, nb, NSEC), off)
    return np.column_stack([np.full(NSEC, x), p[:, 0], p[:, 1]])


def fus_loft(xs, off_fn):
    return loft([fus_ring(x, off_fn(x)) for x in xs])


def xs_between(x0, x1, step=1.5, extra=()):
    n = max(2, int(math.ceil((x1 - x0) / step)) + 1)
    xs = set(np.linspace(x0, x1, n).round(6))
    xs.update(e for e in extra if x0 < e < x1)
    return sorted(xs)


_CA = np.array(P.CANOPY_STATIONS)
_ca = pchip(_CA[:, 0], _CA[:, 1])
_ct = pchip(_CA[:, 0], _CA[:, 2])


def canopy_ring(x, off=0.0):
    a = max(float(_ca(x)) + off, 0.2)
    zbase = fus_dims(x)[1] - 3.0
    top = max(float(_ct(x)) + off - zbase, 0.3)
    p = superellipse(a, top, -3.0, P.CANOPY_N, 2.0, NSEC)
    return np.column_stack([np.full(NSEC, x), p[:, 0], p[:, 1] + zbase])


def fus_t(x):
    return P.FUS_T_FRONT if x < P.FUS_SPLIT_X else P.FUS_T_REAR


_CACHE = {}


def fus_outer(off=0.0):
    """胴体外形(キャノピー込み)のソリッド。off > 0 で外へ膨らませる(すきま用)"""
    key = ('outer', off)
    if key not in _CACHE:
        body = fus_loft(xs_between(0.0, P.FUS_LEN), lambda x: off)
        can = loft([canopy_ring(x, off) for x in xs_between(_CA[0, 0], _CA[-1, 0], 1.0)])
        _CACHE[key] = body + can
    return _CACHE[key]


def straight_loft(x_ref, secs):
    """x_ref での胴体断面(前部胴体の内面から off だけ内側)を x 方向へまっすぐ並べたソリッド。
    secs = [(x, off), ...] を順につなぐ(off を変えれば面取り)。

    胴体はテーパーしているので、差込部を胴体内面に沿わせると奥側の端が差込口より太くなり、
    差し込めない(アンダーカット)。差込部と受け側の穴は差込口の断面のまままっすぐにする"""
    rings = []
    for x, off in secs:
        r = fus_ring(x_ref, -P.FUS_T_FRONT + off)
        r[:, 0] = x
        rings.append(r)
    return loft(rings)


def socket_band(x_ref, length, ramp=1.5):
    """前部胴体の差込口 x_ref から奥へ length の内面を、差込口と同じ断面のまっすぐな穴にする肉盛り。
    その先 ramp で元の内面へ斜めに戻す(段・オーバーハングを作らない)。奥の方向は胴体が太くなる側"""
    sgn = 1.0 if x_ref < P.FUS_LEN / 2 else -1.0     # 機首の差込口は後ろへ、分割面の差込口は前へ
    x_end = x_ref + sgn * length
    x_far = x_end + sgn * ramp
    t = -P.FUS_T_FRONT
    rings = []
    for x in (x_ref - sgn * 0.5, x_end):
        r = fus_ring(x_ref, t)
        r[:, 0] = x
        rings.append(r)
    # 肉盛りの外側は外皮の厚みの中ほど(-0.25)に置き、元の内面と面を重ねない(薄い破片を作らない)。
    # 斜めの戻りの終わりは穴を外皮の中(-0.15)まで広げ、肉盛りがそこで消えるようにする
    rings += [fus_ring(x_far, -0.15), fus_ring(x_far + sgn * 1.0, -0.15)]
    bore = loft(rings)
    lo, hi = sorted((x_ref, x_far + sgn * 0.5))
    body = fus_loft(xs_between(lo - 1, hi + 1, 1.0), lambda x: -0.25)
    return (body - bore) ^ box(lo, hi, -50, 50, -50, 50)


def fuselage_shell():
    out = fus_outer()
    sp = P.FUS_SPLIT_X
    xs = xs_between(-2.0, P.FUS_LEN - P.FUS_T_REAR, 1.5, extra=(sp - 0.01, sp + 0.01))
    inner = fus_loft(xs, lambda x: -fus_t(x))
    can_in = loft([canopy_ring(x, -P.FUS_T_FRONT) for x in xs_between(_CA[0, 0], _CA[-1, 0], 1.0)])
    return out - (inner + can_in)


# =====================================================================
#  推力線(ダウン・ライトスラスト)
# =====================================================================
def thrust_rot():
    """基準の前向き (-1,0,0) を推力線の前向きへ回す回転行列"""
    Ry = geom.rot_matrix('y', -P.DOWN_THRUST_DEG)
    Rz = geom.rot_matrix('z', -P.RIGHT_THRUST_DEG)
    return Rz @ Ry


R_T = thrust_rot()
FWD = R_T @ np.array([-1.0, 0, 0])


def axis_pt(s):
    """推力線上で原点(カウル前面中心)から前へ s の点"""
    return FWD * s


# =====================================================================
#  胴体 前部・後部・ノーズプラグ・ハッチ
# =====================================================================
def fuselage_parts():
    shell = fuselage_shell()
    sp = P.FUS_SPLIT_X
    big = 200.0
    front = shell ^ box(-big, sp, -big, big, -big, big)
    rear = shell ^ box(sp, big + P.FUS_LEN, -big, big, -big, big)
    outer = fus_outer()

    # ---- 前部: ノーズプラグの回り止め切欠き、クリック受け穴(主翼中央部は wing_center() を一体にする) ----
    # 差込口から奥をまっすぐな穴にする(ノーズプラグの差込部・後部胴体のスリーブが入るように)
    front += socket_band(0.0, P.PLUG_SPIGOT_LEN + 0.3)
    front += socket_band(sp, P.SLEEVE_LEN + 0.3)
    a0, zt0, zb0, _, _ = fus_dims(0.0)
    front -= box(-1.0, P.PLUG_KEY_LEN, -P.PLUG_KEY_W / 2, P.PLUG_KEY_W / 2, zt0 - P.FUS_T_FRONT - 1.0, zt0 + 1.0)
    xd = sp - P.SLEEVE_LEN / 2
    front -= cyl_between((xd, -40, 0), (xd, 40, 0), P.DETENT_HOLE_D / 2)

    # 射出フック(後傾した柱)+ 内側の補強板
    xh = D['LAUNCH_HOOK_X']
    zb = fus_dims(xh)[2]
    L, dz = P.LAUNCH_HOOK_LEN, P.LAUNCH_HOOK_DROP
    dx = dz * math.tan(math.radians(P.LAUNCH_HOOK_RAKE_DEG))
    hook2 = np.array([[xh - L / 2, zb + 1.5], [xh + L / 2, zb + 1.5],
                      [xh + L / 2 + dx, zb - dz], [xh - L / 2 + dx + 1.2, zb - dz],
                      [xh - L / 2 + dx, zb - dz + 1.2]])
    front += geom.extrude_xz(hook2, -P.LAUNCH_HOOK_W / 2, P.LAUNCH_HOOK_W / 2) - fus_outer(-P.FUS_T_FRONT - 0.01)
    pl, pw, pt = P.LAUNCH_HOOK_PAD
    front += box(xh - pl / 2, xh + pl / 2, -pw / 2, pw / 2, zb, zb + P.FUS_T_FRONT + pt) ^ outer

    # ---- 後部: 差込スリーブ(+ クリック突起)、ペグ穴とボス、ハッチ開口、尾翼(一体) ----
    # スリーブは分割面の断面のまままっすぐ(先端 0.6 mm は 0.3 mm 面取りして入れやすく)
    off_o = -P.FIT
    x_tip = sp - P.SLEEVE_LEN
    s_out = straight_loft(sp, [(x_tip, off_o - 0.3), (x_tip + 0.6, off_o), (sp + 1.5, off_o)])
    s_in = straight_loft(sp, [(x_tip - 1, off_o - P.SLEEVE_T), (sp + 2.5, off_o - P.SLEEVE_T)])
    sleeve = s_out - s_in
    # 後部シェルへつなぐ帯(分割面の後ろ 1.5 mm で外皮からスリーブ内面まで)
    bridge = (outer - s_in) ^ box(sp, sp + 1.5, -50, 50, -50, 50)
    rear += sleeve + bridge
    # 回り止めキー(上下)。スリーブの内面から胴体の外面まで(外皮と面一)。前部胴体の後ろ端に、後ろが開いた切欠きで受ける
    kw, kl = P.SLEEVE_KEY_W, P.SLEEVE_KEY_LEN
    for z0, z1 in ((0.0, 40.0), (-40.0, 0.0)):
        rear += (box(sp - kl, sp + 0.5, -kw / 2, kw / 2, z0, z1) ^ outer) - s_in
        front -= box(sp - kl - P.FIT, sp + 1.0, -kw / 2 - P.FIT, kw / 2 + P.FIT, z0, z1) ^ fus_outer(0.6)
    a_s = fus_dims(sp)[0] - P.FUS_T_FRONT - P.FIT
    for sgn in (-1, 1):
        yc = sgn * (a_s + P.DETENT_H - P.DETENT_R)
        rear += m3d.Manifold.sphere(P.DETENT_R, 24).translate([xd, yc, 0])

    # ペグは胴体の側面から左右に通す。穴のまわりはボス(外へ PAD_T、内側へはハッチ開口の縁まで)で
    # 支え面を長くする(ゴムの張力で穴の前側が押される)
    px, pz = P.MOTOR_PEG_X, P.MOTOR_PEG_Z
    a_p = fus_dims(px)[0]
    for sgn in (-1, 1):
        rear += cyl_between((px, sgn * P.HATCH_HALF_W, pz), (px, sgn * (a_p + P.MOTOR_PEG_PAD_T), pz),
                            P.MOTOR_PEG_PAD_D / 2, 48)
    rear -= cyl_between((px, -30, pz), (px, 30, pz), P.MOTOR_PEG_D / 2 + P.FIT, 48)

    rear -= box(P.HATCH_X0, P.HATCH_X1, -P.HATCH_HALF_W, P.HATCH_HALF_W, -40, -1.5)

    # 水平尾翼・垂直尾翼・背びれ。胴体の中(ゴム室)へは出さない
    cavity = fus_loft(xs_between(P.FUS_SPLIT_X, P.FUS_LEN - P.FUS_T_REAR, 1.0), lambda x: -P.FUS_T_REAR)
    rear += tail_unit() - cavity
    rear += tail_base_fillet() - cavity
    rear += tail_skin_doubler()
    return front, rear


def nose_plug():
    a0 = fus_dims(0.0)[0]
    T = P.PLUG_FACE_T
    face = cyl_between((-T, 0, 0), (0, 0, 0), a0, 64)
    # 空気取入口風の肉抜き(外周リングとボスの間、スポークを残す)
    hole = cyl_between((-T - 1, 0, 0), (1, 0, 0), a0 - P.PLUG_RING_W, 64) \
        - cyl_between((-T - 2, 0, 0), (2, 0, 0), D['PLUG_BOSS_D'] / 2 + 0.8, 32)
    for k in range(P.PLUG_SPOKES):
        ang = math.pi / 4 + 2 * math.pi * k / P.PLUG_SPOKES
        R = geom.affine(geom.rot_matrix('x', math.degrees(ang)))
        hole -= box(-T - 3, 3, -P.PLUG_SPOKE_W / 2, P.PLUG_SPOKE_W / 2, 0, a0).transform(R)
    face -= hole
    # 差込部
    # 差込口(x=0)の断面のまままっすぐ。奥の端 0.6 mm は 0.3 mm 面取り
    L = P.PLUG_SPIGOT_LEN
    s_out = straight_loft(0.0, [(-0.5, -P.FIT), (L - 0.6, -P.FIT), (L, -P.FIT - 0.3)])
    s_in = straight_loft(0.0, [(-1.0, -P.FIT - P.PLUG_SPIGOT_T), (L + 1, -P.FIT - P.PLUG_SPIGOT_T)])
    plug = face + ((s_out - s_in) ^ box(0, P.PLUG_SPIGOT_LEN, -50, 50, -50, 50))
    # 回り止めキー(上)
    zt0 = fus_dims(0.0)[1]
    key = box(-0.5, P.PLUG_KEY_LEN - P.FIT, -P.PLUG_KEY_W / 2 + P.FIT, P.PLUG_KEY_W / 2 - P.FIT,
              zt0 - P.FUS_T_FRONT - P.FIT - P.PLUG_SPIGOT_T, zt0 + 1)
    plug += key ^ fus_outer()
    # おもり室(下、上面開放の箱。差込部の内側に沿わせる)
    w, h, dpt = P.BALLAST_POCKET
    zb_in = fus_dims(0.0)[2] + P.FUS_T_FRONT + P.FIT + P.PLUG_SPIGOT_T
    cup = box(0.0, dpt, -w / 2, w / 2, zb_in - 2, zb_in + h) \
        - box(0.6, dpt - 0.6, -w / 2 + 0.6, w / 2 - 0.6, zb_in - 1.4, zb_in + h + 1)
    plug += cup ^ s_out
    # ボス(推力線に沿う突起)。プロペラのハブがかぶさって回る軸受で、中をゴムが通る
    s_tip, ch = D['BOSS_FRONT_S'], P.PLUG_BOSS_TIP_CH
    rb, rr = D['PLUG_BOSS_D'] / 2, P.RUBBER_BORE_D / 2
    plug += cyl_between(axis_pt(-P.PLUG_BOSS_BACK), axis_pt(s_tip - ch), rb, 64)
    plug += cyl_between(axis_pt(s_tip - ch - 0.01), axis_pt(s_tip), rb, 64, r1=rb - ch)    # 先端外周の面取り
    plug -= cyl_between(axis_pt(-P.PLUG_BOSS_BACK - 1), axis_pt(s_tip + 1), rr, 64)
    # ゴム穴の後ろの入口を面取り(ゴムがこすれても切れにくく)
    c = P.PLUG_BORE_CH
    plug -= cyl_between(axis_pt(-P.PLUG_BOSS_BACK - 0.01), axis_pt(-P.PLUG_BOSS_BACK + c), rr + c, 64, r1=rr)
    return plug


def hatch():
    shell = fuselage_shell()
    f = P.FIT
    skin = shell ^ box(P.HATCH_X0 + f, P.HATCH_X1 - f, -P.HATCH_HALF_W + f, P.HATCH_HALF_W - f, -40, -1.5 - f)
    # 前端の舌(胴体内面に掛かる)と、そこへつなぐ段
    tin_o = fus_loft(xs_between(P.HATCH_X0 - P.HATCH_TONGUE_LEN, P.HATCH_X0 + 2, 1.0), lambda x: -P.FUS_T_REAR - f)
    tin_i = fus_loft(xs_between(P.HATCH_X0 - P.HATCH_TONGUE_LEN - 1, P.HATCH_X0 + 3, 1.0),
                     lambda x: -P.FUS_T_REAR - f - 0.6)
    w = P.HATCH_HALF_W - 1.0
    tongue = (tin_o - tin_i) ^ box(P.HATCH_X0 - P.HATCH_TONGUE_LEN, P.HATCH_X0 + 1.5, -w, w, -40, -1.5)
    step = (fus_outer() - tin_i) ^ box(P.HATCH_X0 + f, P.HATCH_X0 + 1.5, -w, w, -40, -1.5)
    h = skin + tongue + step
    # ペグを通すフランジ(左右の内側)
    px, pz = P.MOTOR_PEG_X, P.MOTOR_PEG_Z
    yo = P.HATCH_HALF_W - f
    # フランジが入ってよい所: 胴体内面から FIT 内側 + ハッチ開口の中(尾部コーンは細く、側壁とすきまを取る)
    xr = xs_between(px - 6, px + 6, 1.0)
    room = fus_loft(xr, lambda x: -P.FUS_T_REAR - f) + \
        (box(px - 6, px + 6, -yo, yo, -40, -1.5 - f) ^ fus_loft(xr, lambda x: -f))
    for sgn in (-1, 1):
        y0, y1 = sorted((sgn * yo, sgn * (yo - P.HATCH_FLANGE_T)))
        r_fl = P.MOTOR_PEG_D / 2 + P.FIT + 1.2
        fl = box(px - 4, px + 4, y0, y1, -40, pz) + cyl_between((px, y0, pz), (px, y1, pz), r_fl, 32)
        h += fl ^ room
    h -= cyl_between((px, -30, pz), (px, 30, pz), P.MOTOR_PEG_D / 2 + P.FIT)
    return h


def motor_peg():
    """機尾のゴム掛けペグ。胴体の側面の穴 → ハッチのフランジ → ゴムの輪 → フランジ → 反対側の穴 と通す。
    +Y 側に抜け止めの頭、反対側の先端は面取り(差し込みやすく)。
    下面(-Z)を半径の MOTOR_PEG_FLAT 倍の所で平らに切り、そこを床にして寝かせて刷る
    (押出がペグの長さ方向に並んで曲げに強い。張力は前向きなので、当たる前側は丸いまま)"""
    px, pz = P.MOTOR_PEG_X, P.MOTOR_PEG_Z
    r = P.MOTOR_PEG_D / 2
    y_out = fus_dims(px)[0] + P.MOTOR_PEG_PAD_T          # ボスの外面
    y_tip = -(y_out + P.MOTOR_PEG_PROTRUDE)
    hd, ht = P.MOTOR_PEG_HEAD
    peg = cyl_between((px, y_tip + 0.6, pz), (px, y_out + 0.05, pz), r, 48)
    peg += cyl_between((px, y_tip, pz), (px, y_tip + 0.61, pz), r, 48, r1=r - 0.6)
    peg += cyl_between((px, y_out + 0.05, pz), (px, y_out + 0.05 + ht, pz), hd / 2, 48)
    z_flat = pz - P.MOTOR_PEG_FLAT * r
    return peg ^ box(px - 10, px + 10, y_tip - 1, y_out + ht + 1, z_flat, pz + 10)


# =====================================================================
#  主翼(局所座標: 翼面内のスパン方向距離 s、翼弦方向 x、翼面に垂直 z')
# =====================================================================
M_W, P_W = P.WING_CAMBER, P.WING_CAMBER_POS
_c0 = P.WING_ROOT_CHORD


def c_lin(s):
    return _c0 * (1 - (1 - P.WING_TAPER) * (s / S_TIP) / P.WING_ETA_TIP)


_YC_SPAR = float(camber(P.SPAR_FRAC, M_W, P_W)[0])
K_CH = P.SPAR_CHAMFER          # 前縁側の斜面(深さ 1 に対して翼弦方向 K_CH。前縁を下にして刷るとき鉛直から 40°)


def x_rod(s):
    """主桁(= ねじり下げの回転軸)の翼弦方向位置"""
    return D['WING_REF_X'] - (P.WING_REF_FRAC - P.SPAR_FRAC) * c_lin(s)


def z_axis(s):
    """ねじり軸の z'(桁の位置の翼板中立面)"""
    return _YC_SPAR * c_lin(s)


def theta(s):
    u = min(max((abs(s) - S0) / (S_TIP - S0), 0.0), 1.0)
    return math.radians(P.WING_INCIDENCE_DEG - P.WING_WASHOUT_DEG * u)


def twist2d(pts, s):
    """局所 (x, z') 点列を桁(ねじり軸)まわりに取付角 + ねじり下げだけ回す"""
    th = theta(s)
    xr, zr = x_rod(s), z_axis(s)
    dx, dz = pts[:, 0] - xr, pts[:, 1] - zr
    c, sn = math.cos(th), math.sin(th)
    return np.stack([xr + dx * c + dz * sn, zr - dx * sn + dz * c], 1)


def to_world(pts2, s, z0):
    """局所 (x, z') と s → 右翼の組立座標"""
    pts2 = np.asarray(pts2, float)
    s = np.broadcast_to(np.asarray(s, float), (len(pts2),))
    x = pts2[:, 0]
    y = s * CG - pts2[:, 1] * SG
    z = z0 + s * SG + pts2[:, 1] * CG
    return np.stack([x, y, z], 1)


def slab_local(poly2, s_a, s_b, z0):
    """局所 (x, z') の多角形を s ∈ [s_a, s_b] に押し出して組立座標へ"""
    poly = np.asarray(poly2, float)
    if geom._area2(poly) < 0:
        poly = poly[::-1]
    ext = CS([poly]).extrude(s_b - s_a)
    M = [[1, 0, 0, 0], [0, -SG, CG, s_a * CG], [0, CG, SG, z0 + s_a * SG]]
    return ext.transform(M)


def wing_section(s, z0, t):
    x_le, c = geom.wing_planform(abs(s) / S_TIP, P)
    p = plate_section(c, t, M_W, P_W)
    p = np.stack([p[:, 0] + x_le, p[:, 1]], 1)
    return to_world(twist2d(p, s), s, z0)


def camber_z(x, s):
    """ねじり前の局所座標で、x での翼板中立面の z'"""
    x_le, c = geom.wing_planform(abs(s) / S_TIP, P)
    return float(camber((x - x_le) / c, M_W, P_W)[0] * c)


def wing_z0():
    """中心での翼上面が胴体下面から WING_GAP_FUS 下になる z0(翼面の基準高さ)"""
    need = []
    for s in np.linspace(-1.0, S0, 8):
        pts = wing_section(s, 0.0, P.CENTER_T)
        for x, y, z in pts:
            zs = fus_surface_z(x, y)
            if zs is not None and 0 <= x <= P.FUS_LEN:
                need.append(zs - P.WING_GAP_FUS - z)
    return min(need)


Z0 = None


def _z0():
    global Z0
    if Z0 is None:
        Z0 = wing_z0()
    return Z0


# ---- 主桁・ジョイナー(ねじり前の局所座標 (x, z')) ----
def spar_poly(s, w, z_bot, xc=None, n=12):
    """桁の断面: 下面 z_bot・下面の幅 w(中心 xc)。後縁側は垂直、前縁側は K_CH の斜面で翼板下面へ。
    上辺は翼板の中へ 0.2 食い込ませて一体にする"""
    xc = x_rod(s) if xc is None else xc
    x_lb, xb = xc - w / 2, xc + w / 2
    z_skin = camber_z(xc, s) - P.WING_T / 2
    xa = x_lb - K_CH * (z_skin - z_bot)
    xs = np.linspace(xa, xb, n)
    top = np.array([[x, camber_z(x, s) - P.WING_T / 2 + 0.2] for x in xs])
    return np.vstack([top, [[xb, z_bot], [x_lb, z_bot]]])


def joiner_ref():
    """ジョイナーの基準: 翼弦方向の中心 x と、穴の天井の z'(付け根 S0 の断面で)"""
    xs = x_rod(S0)
    zt = camber_z(xs, S0) - P.WING_T / 2 - P.JOINER_TOP_GAP
    return xs, zt


def joiner_rect(grow_x, z_lo, z_hi):
    xs, _ = joiner_ref()
    hw = P.JOINER_W / 2 + grow_x
    return np.array([[xs - hw, z_lo], [xs + hw, z_lo], [xs + hw, z_hi], [xs - hw, z_hi]])


def joiner_hole_rect():
    _, zt = joiner_ref()
    f = P.PIN_FIT
    return joiner_rect(f, zt - P.JOINER_H - 2 * f, zt)


def spar_root_poly(s=None):
    """ジョイナーの穴を囲む太い桁の断面(主翼の付け根側・前部胴体の中央部の受け)"""
    xs, zt = joiner_ref()
    f, wl = P.PIN_FIT, P.JOINER_WALL
    z_bot = zt - P.JOINER_H - 2 * f - wl
    return spar_poly(S0, P.JOINER_W + 2 * f + 2 * wl, z_bot, xc=xs), z_bot


def joiner_body(side='right'):
    """ジョイナー(平置きで刷る角棒)。組立状態: 前部胴体の中央部の穴の奥 0.3 手前 〜 主翼の穴の奥 0.3 手前。両端 0.4 面取り"""
    z0 = _z0()
    _, zt = joiner_ref()
    f = P.PIN_FIT
    s_a, s_b = S0 - P.SPAR_SOCKET_LEN + 0.3, S0 + P.JOINER_IN_WING - 0.3
    ch = 0.4
    rings = []
    for s, g in ((s_a, -ch), (s_a + ch, 0.0), (s_b - ch, 0.0), (s_b, -ch)):
        r = joiner_rect(g, zt - f - P.JOINER_H - g, zt - f + g)
        rings.append(to_world(twist2d(r, S0), s, z0))
    j = loft(rings)
    return j.mirror([0, 1, 0]) if side == 'left' else j


def root_profile(s):
    """付け根リブ/中央部側壁の断面(ねじり前の局所座標)。上辺 = 翼板中立面、下辺 = 桁の下面と同じ高さで平ら。
    前縁側の下の角は K_CH の斜面(前縁を下にして刷るとき張り出さない)"""
    x_le, c = geom.wing_planform(abs(s) / S_TIP, P)
    xa, xb = x_le + 1.0, x_le + c - 1.0
    xs = np.linspace(xa, xb, 30)
    top = np.array([[x, camber_z(x, s)] for x in xs])
    _, zb = spar_root_poly()
    x_c = xa + K_CH * (top[0, 1] - zb)
    poly = np.vstack([top, [[xb, zb], [x_c, zb]]])
    return poly, zb, xa, xb


def s_dir():
    return np.array([0.0, CG, SG])


def Z0_SHIFT():
    """s 方向の平面 n·p = S0 は z0 だけ持ち上がっているので、その分の補正(n·(0,0,z0))"""
    return _z0() * SG


def spar_stations():
    """主桁の断面の並び [(s, 局所断面)]。ジョイナーの穴の区間は太い断面のまま、その先で細くしてテーパー"""
    poly_r, _ = spar_root_poly()
    s1 = S0 + P.JOINER_IN_WING + 1.0
    s2 = s1 + 4.0
    out = [(s1, twist2d(poly_r, S0))]
    for s in np.linspace(s2, P.SPAR_END_S, 14):
        u = (s - s2) / (P.SPAR_END_S - s2)
        h = P.SPAR_H_ROOT + (P.SPAR_H_TIP - P.SPAR_H_ROOT) * u
        w = P.SPAR_W_ROOT + (P.SPAR_W_TIP - P.SPAR_W_ROOT) * u
        zb = camber_z(x_rod(s), s) - P.WING_T / 2 - h
        out.append((s, twist2d(spar_poly(s, w, zb), s)))
    return out


def wing_half_right():
    z0 = _z0()
    s_end = S_TIP * 0.9997
    us = np.linspace(0, 1, 72)
    ss = S0 + (s_end - S0) * np.sin(us * math.pi / 2)
    plate = loft([wing_section(s, z0, P.WING_T) for s in ss])
    parts = [plate]
    # リブ(前縁側の立ち上がりは K_CH の斜面までに抑える)
    k = 1
    while True:
        si = S0 + k * P.RIB_PITCH
        if si > S_TIP * 0.92:
            break
        x_le, c = geom.wing_planform(si / S_TIP, P)
        xa, xb = x_le + 0.05 * c, x_le + 0.92 * c
        xs = np.linspace(xa, xb, 26)
        dmax = P.RIB_DEPTH * math.sqrt(c / _c0)
        w = (xs - xa) / (xb - xa)
        dep = 0.3 + (dmax - 0.3) * np.sin(np.pi * w) ** 0.6
        dep = np.minimum(dep, 0.3 + (xs - xa) / K_CH)
        top = np.array([[x, camber_z(x, si)] for x in xs])
        bot = np.stack([xs, top[:, 1] - P.WING_T / 2 - dep], 1)[::-1]
        poly = twist2d(np.vstack([top, bot]), si)
        parts.append(slab_local(poly, si - P.RIB_T / 2, si + P.RIB_T / 2, z0))
        k += 1
    # 主桁: 付け根〜ジョイナーの穴の先までは穴を囲む太い断面、その先はテーパー
    poly_r, _ = spar_root_poly()
    st = spar_stations()
    parts.append(slab_local(twist2d(poly_r, S0), S0 - 0.5, st[0][0], z0))
    parts.append(loft([to_world(p, s, z0) for s, p in st]))
    # 付け根リブ
    poly, _, _, _ = root_profile(S0)
    parts.append(slab_local(twist2d(poly, S0), S0, S0 + P.ROOT_RIB_T, z0))
    w_ = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    w_ = w_.trim_by_plane(s_dir().tolist(), S0 + Z0_SHIFT())     # 付け根面(s = S0)より外だけ
    # ジョイナーの穴
    w_ -= slab_local(twist2d(joiner_hole_rect(), S0), S0 - 1.0, S0 + P.JOINER_IN_WING, z0)
    return w_


def _ccw(poly):
    poly = np.asarray(poly, float)
    return poly[::-1] if geom._area2(poly) < 0 else poly


def wing_center():
    """主翼中央部(前部胴体と一体)。翼板・左右の側壁(ジョイナーの角穴)・中央キールを胴体の下面に一体で付ける。
    前部胴体と同じく機首を下にして刷るので、翼板の前縁の前に、胴体下面から 40°(K_CH)で下りるフェアリングを付けて
    前縁を胴体から立ち上げる(前縁が宙に浮かない)"""
    z0 = _z0()
    parts = []
    ss = np.linspace(-1.5, S0, 6)
    parts.append(loft([wing_section(s, z0, P.CENTER_T) for s in ss]))
    # 側壁(付け根リブと同じ断面を上へ伸ばし、あとで胴体の中を削る)。前縁側は上下とも K_CH の斜面
    poly, zb, xa, xb = root_profile(S0)
    zc = poly[0, 1]
    wall = np.array([[xa + K_CH * (zc - zb), zb], [xb, zb], [xb, 16.0], [xa + K_CH * (16.0 - zc), 16.0], [xa, zc]])
    parts.append(slab_local(twist2d(wall, S0), S0 - P.CENTER_WALL_T, S0, z0))
    # ジョイナーの受け(主翼の付け根の桁と同じ断面)
    poly_r, _ = spar_root_poly()
    parts.append(slab_local(twist2d(poly_r, S0), S0 - P.SPAR_SOCKET_LEN - 1.0, S0, z0))
    half = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    half = half.trim_by_plane((-s_dir()).tolist(), -(S0 + Z0_SHIFT()))   # 付け根面より内側だけ
    holes = slab_local(twist2d(joiner_hole_rect(), S0), S0 - P.SPAR_SOCKET_LEN, S0 + 1.0, z0)
    holes = holes + holes.mirror([0, 1, 0])
    half = half.trim_by_plane([0, 1, 0], 0.0)
    wc = half + half.mirror([0, 1, 0])
    # 中央キール: 翼板の下(前縁〜後縁)から翼板の上の胴体下面まで通る縦の板
    x_le0, c0 = geom.wing_planform(0.0, P)
    sec = wing_section(0.0, z0, P.CENTER_T)
    zmin = sec[:, 2].min()
    keel_bot = zmin - 1.0
    xa = x_le0 + 1.0
    z_le = float(sec[np.argmin(np.abs(sec[:, 0] - xa)), 2])          # 前縁付近の翼板の高さ
    web_sec = CS([_ccw([[xa + K_CH * (z_le - keel_bot), keel_bot], [x_le0 + c0 - 1.0, keel_bot],
                            [x_le0 + c0 - 1.0, -6.0], [xa, -6.0], [xa, z_le]])])
    wc += web_sec.extrude(P.KEEL_W).transform([[1, 0, 0, 0], [0, 0, 1, -P.KEEL_W / 2], [0, 1, 0, 0]])
    # 前縁のフェアリング: 翼板の前縁から前上がりに K_CH の斜面で胴体下面へ。後ろは前縁から CENTER_LE_FAIR まで
    zl = float(sec[np.argmin(sec[:, 0]), 2])                          # 前縁の高さ
    x0 = float(sec[:, 0].min()) - 0.3                                 # 前縁の丸めの先まで覆う
    x1 = x_le0 + P.CENTER_LE_FAIR
    near = sec[np.abs(sec[:, 0] - x1) < 1.0]
    z1 = float(near[:, 2].max())                                    # x1 での翼板上面
    ztop = -6.0
    fair = CS([_ccw([[x0, zl], [x1, z1], [x1, ztop], [x0 - K_CH * (ztop - zl), ztop]])])
    # 右半分を作り、主翼の付け根面(上反角で傾いた面)より内側だけ残して左右に写す
    fh = fair.extrude(S0 + 2).transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]])
    fh = fh.trim_by_plane((-s_dir()).tolist(), -(S0 + Z0_SHIFT()))
    wc += fh + fh.mirror([0, 1, 0])
    # 胴体の中(ゴム室)を削り、胴体より上へ出る側壁を落とす。外皮の中に残った分で胴体と一体になる
    xs = xs_between(x_le0 - 15, x_le0 + c0 + 3, 1.0)
    wc -= fus_loft(xs, lambda x: -P.FUS_T_FRONT)
    wc = wc ^ box(x_le0 - 30, x_le0 + c0 + 5, -40, 40, -40, -2.0)
    wc -= holes
    return wc, keel_bot


# =====================================================================
#  尾翼
# =====================================================================
def ht_pivot_z():
    """取付角の回転中心(x = HT_PIVOT_X、翼板の厚みの中央)の z"""
    hx = D['HT_PIVOT_X']
    return fus_dims(hx)[1] + P.HT_PLATE_H + P.HT_T / 2


def ht_frame():
    """尾翼(水平・垂直)の局所 → 組立: 回転中心まわりに取付角だけ回す"""
    hx, zp = D['HT_PIVOT_X'], ht_pivot_z()
    R = geom.rot_matrix('y', P.HT_INCIDENCE_DEG)
    t = np.array([hx, 0, zp]) - R @ np.array([hx, 0, zp])
    return geom.affine(R, t)


def ht_levels():
    """局所座標での (翼板下面, 翼板中央, 翼板上面 = 垂直尾翼の付け根) の z"""
    plate_bot = ht_pivot_z() - P.HT_T / 2
    return plate_bot, plate_bot + P.HT_T / 2, plate_bot + P.HT_T


def xz_prism(poly, y0, y1):
    """XZ 面の多角形を Y ∈ [y0, y1] に押し出す"""
    return CS([_ccw(poly)]).extrude(y1 - y0).transform([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]])


def h_tail_local():
    """水平尾翼(取付角を付ける前の局所座標)。平板 + 下面のスパン方向補強リブ"""
    plate_bot, mid, top = ht_levels()
    half = P.HT_SPAN / 2
    us = np.linspace(-1, 1, 81)
    etas = np.sign(us) * np.sin(np.abs(us) * math.pi / 2) * 0.9997
    rings = []
    for e in etas:
        x_le, c = geom.ht_planform(abs(e), P)
        p = plate_section(c, P.HT_T, 0.0, 0.5, n_side=12, n_cap=4)
        rings.append(np.column_stack([p[:, 0] + x_le, np.full(len(p), e * half), p[:, 1] + mid]))
    ht = loft(rings)
    # 尾端を下にして刷るので、補強リブの後ろ側(造形の下側)の面は K_CH の斜面にする
    x_ref = P.HT_LE_X + P.HT_REF_FRAC * P.HT_ROOT_CHORD
    xa, xb, zb = x_ref - P.HT_STIFF_W / 2, x_ref + P.HT_STIFF_W / 2, plate_bot - P.HT_STIFF_DEPTH
    ht += xz_prism([[xa, zb], [xb, zb], [xb + K_CH * (mid - zb), mid], [xa, mid]], -0.85 * half, 0.85 * half)
    return ht


def v_tail_local():
    _, _, zr = ht_levels()
    R0, R1, T0, T1, H = P.VT_ROOT_X0, P.VT_ROOT_X1, P.VT_TIP_X0, P.VT_TIP_X1, P.VT_HEIGHT
    outline = CS([np.array([[R0, zr - 0.1], [R1, zr - 0.1], [T1, zr + H], [T0, zr + H]])])
    rnd = outline.offset(-P.VT_TIP_R, m3d.JoinType.Round, 2.0, 48).offset(P.VT_TIP_R, m3d.JoinType.Round, 2.0, 48)
    # 丸めるのは上端の 2 隅だけ(付け根側の鋭角は元の形を残す)
    zc = zr + H - 1.6 * P.VT_TIP_R
    low = outline ^ CS([np.array([[R0 - 5, zr - 1], [T1 + 5, zr - 1], [T1 + 5, zc], [R0 - 5, zc]])])
    sh = rnd + low
    vt = sh.extrude(P.VT_T).transform([[1, 0, 0, 0], [0, 0, 1, -P.VT_T / 2], [0, 1, 0, 0]])
    # 付け根の左右のすみ肉。垂直尾翼の外形の中に収め、後ろ端(造形の下側)は K_CH の斜面で 0 まで下げる
    h = P.VT_T / 2
    right = [[h + e, zr + z] for e, z in P.VT_FILLET]
    prof = [[-y, z] for y, z in right[::-1]] + right
    prof = [[prof[0][0], zr - 0.1]] + prof + [[prof[-1][0], zr - 0.1]]
    fil = yz_prism(prof, R0 - 1, R1 + 1)
    hmax = P.VT_FILLET[-1][1]
    x_end = R1 - 0.3
    cut = xz_prism([[R0 - 5, zr - 1], [x_end + K_CH * 1, zr - 1], [x_end - K_CH * hmax, zr + hmax],
                    [x_end - K_CH * hmax, zr + hmax + 1], [R0 - 5, zr + hmax + 1]], -5, 5)
    inside = (rnd + low).offset(-0.3, m3d.JoinType.Round).extrude(10).transform(
        [[1, 0, 0, 0], [0, 0, 1, -5], [0, 1, 0, 0]])
    vt += fil ^ cut ^ inside
    # 左右の縦リブ(翼弦比 VT_RIBS[0] の線に沿って上へ細くなる)。後ろ側(造形の下側)は K_CH の斜面
    frac, w, d0, hr = P.VT_RIBS

    def sec(hh, d, sgn):
        x_le = R0 + (T0 - R0) * hh / H
        c = (R1 - R0) + ((T1 - T0) - (R1 - R0)) * hh / H
        x0 = x_le + frac * c - w / 2
        z = zr + hh
        return [(x0, sgn * (h - 0.1), z), (x0 + w + K_CH * d, sgn * (h - 0.1), z),
                (x0 + w, sgn * (h + d), z), (x0, sgn * (h + d), z)]
    for sgn in (-1, 1):
        pts = sec(-0.1, d0, sgn) + sec(hr, 0.02, sgn)
        vt += m3d.Manifold.hull_points([list(map(float, q)) for q in pts])
    return vt


def yz_prism(poly, x0, x1):
    """YZ 面の多角形を X ∈ [x0, x1] に押し出す"""
    return CS([_ccw(poly)]).extrude(x1 - x0).transform([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]])


def ht_gusset_local():
    """水平尾翼の付け根の下面の当て板: 背びれの横で厚さ HT_GUSSET[1]、外へ向かって 0 まで薄くなるくさび。
    翼弦方向は翼の外形の 0.3 mm 内側まで、後ろ端(造形の下側)は K_CH の斜面で 0 まで薄くする"""
    plate_bot, mid, top = ht_levels()
    yd, hd = P.HT_GUSSET
    w = P.HT_KEEL_W / 2
    g = yz_prism([[-yd, plate_bot + 0.05], [-w, plate_bot - hd], [w, plate_bot - hd], [yd, plate_bot + 0.05]],
                 P.HT_LE_X - 5, P.HT_LE_X + P.HT_ROOT_CHORD + 5)
    half = P.HT_SPAN / 2
    ys = np.linspace(0, (yd + 1) / half, 12)
    pf = [geom.ht_planform(e, P) for e in ys]
    le = [[x + 0.3, e * half] for (x, c), e in zip(pf, ys)]
    te = [[x + c - 0.3, e * half] for (x, c), e in zip(pf, ys)]
    outline = le[::-1] + [[x, -y] for x, y in le[1:]] + [[x, -y] for x, y in te[::-1][:-1]] + te
    plan = CS([_ccw(outline)]).extrude(20).translate([0, 0, plate_bot - 10])
    x_t = min(p[0] for p in te)
    cut = xz_prism([[P.HT_LE_X - 6, plate_bot - hd - 1], [x_t - K_CH * (hd + 1), plate_bot - hd - 1],
                    [x_t, plate_bot], [x_t, top + 1], [P.HT_LE_X - 6, top + 1]], -yd - 1, yd + 1)
    return g ^ plan ^ cut


def tail_keel_local():
    """背びれ(キール): 胴体上面から翼板・垂直尾翼の付け根までの縦の板(幅 HT_KEEL_W)。
    前縁は垂直尾翼の前縁の線を胴体まで延ばす。後縁は翼板の後縁の手前から前下がりの K_CH の斜面
    (尾端を下にして刷るとき、下を向く面を鉛直から 40° 以内に)。下端は胴体の外皮の中まで"""
    plate_bot, mid, top = ht_levels()
    le0, c0 = geom.ht_planform(0.0, P)
    xb = le0 + c0 - 1.5
    hx = D['HT_PIVOT_X']
    z_low = min(fus_dims(x)[1] for x in np.linspace(P.VT_ROOT_X0 - 10, xb, 30)) - 2.0
    k_le = (P.VT_TIP_X0 - P.VT_ROOT_X0) / P.VT_HEIGHT          # 垂直尾翼の前縁の傾き dx/dz
    poly = [[P.VT_ROOT_X0 - k_le * (top - z_low), z_low], [xb - K_CH * (mid - z_low), z_low],
            [xb, mid], [xb, top - 0.05], [P.VT_ROOT_X0, top - 0.05]]
    return xz_prism(poly, -P.HT_KEEL_W / 2, P.HT_KEEL_W / 2)


def tail_unit():
    """水平尾翼 + 垂直尾翼 + 背びれ(組立座標)。後部胴体と一体で刷る"""
    return (h_tail_local() + v_tail_local() + tail_keel_local() + ht_gusset_local()
            + ht_root_ribs_local()).transform(ht_frame())


def ht_root_ribs_local():
    """水平尾翼の下面のスパン方向リブ(付け根で深く、外へ向かって浅くなる)。後ろ側(造形の下側)は K_CH の斜面"""
    plate_bot, mid, top = ht_levels()
    half = P.HT_SPAN / 2
    w = P.HT_STIFF_W
    out = None
    for frac, d0, d1, ye in P.HT_ROOT_RIBS:
        def sec(y, d):
            x_le, c = geom.ht_planform(abs(y) / half, P)
            x0 = x_le + frac * c - w / 2
            zb = plate_bot - d
            return [(x0, y, mid), (x0 + w + K_CH * (mid - zb), y, mid), (x0 + w, y, zb), (x0, y, zb)]
        for sgn in (-1, 1):
            pts = sec(0.0, d0) + sec(sgn * ye, max(d1, 0.02))
            hull = m3d.Manifold.hull_points([list(map(float, q)) for q in pts])
            out = hull if out is None else out + hull
    return out


def tail_keel_span():
    """背びれが胴体上面と交わる前後端の x(組立座標。取付角の回転 1.4° は小さいので無視)"""
    plate_bot, mid, top = ht_levels()
    le0, c0 = geom.ht_planform(0.0, P)
    xb = le0 + c0 - 1.5
    k_le = (P.VT_TIP_X0 - P.VT_ROOT_X0) / P.VT_HEIGHT
    xs = np.linspace(170, 228, 2321)
    zt = np.array([fus_dims(x)[1] for x in xs])
    front = xs[np.argmin(np.abs(xs - (P.VT_ROOT_X0 - k_le * (top - zt))))]
    rear = xs[np.argmin(np.abs(xs - (xb - K_CH * (mid - zt))))]
    return float(front), float(rear)


def tail_base_fillet():
    """背びれと胴体上面のすみ肉(組立座標)。各 x で胴体上面の高さに置いた台形断面を、隣どうし hull でつなぐ。
    前後端は高さを 0 まで下げる(後ろ端は造形の下側なので斜面を鉛直から 40° 以内に)"""
    x0, x1 = tail_keel_span()
    f = P.TAIL_BASE_FILLET
    w = P.HT_KEEL_W / 2
    L = K_CH * f + 0.5
    xs = np.linspace(x0, x1, max(8, int((x1 - x0) / 1.5)))
    secs = []
    for x in xs:
        s_ = min(1.0, (x - x0) / L, (x1 - x) / L)
        fe = max(f * s_, 0.05)
        zs = fus_surface_z(x, w + fe, top=True) - 0.4
        zt = fus_dims(x)[1] + fe
        pts = [(x, -w - fe, zs), (x, w + fe, zs), (x, w, zt), (x, -w, zt)]
        secs.append(pts)
    out = None
    for a, b in zip(secs[:-1], secs[1:]):
        seg = m3d.Manifold.hull_points([list(map(float, p)) for p in a + b])
        out = seg if out is None else out + seg
    return out


def tail_skin_doubler():
    """背びれの下の胴体上面を内側から厚くする帯(組立座標)。背びれの後ろ端の先(x = 224)まで。
    後ろ端(造形の下側)は厚みを K_CH の斜面で 0 まで減らす(尾端は細く、内側へ厚くできない)"""
    x0, t, hw = P.TAIL_SKIN_DOUBLER
    x1 = 224.0
    L = K_CH * t + 0.3
    xs = xs_between(x0, x1, 1.0)
    band = fus_loft(xs, lambda x: -P.FUS_T_REAR + 0.05) - fus_loft(
        xs_between(x0 - 1, x1 + 1, 0.5), lambda x: -P.FUS_T_REAR - t * min(1.0, max(0.02, (x1 - x) / L)))
    return band ^ box(x0, x1, -hw, hw, P.MOTOR_PEG_Z + 4.8, 40)


# =====================================================================
#  プロペラ・スピナー(基準姿勢: 軸 = -X 前向き、後ろから見て時計回り。最後に推力線へ回す)
# =====================================================================
def prop_frame():
    """プロペラ基準座標(原点 = 羽根基準面の軸上) → 組立"""
    return geom.affine(R_T, axis_pt(D['PROP_S']))


def propeller():
    R = P.PROP_D / 2
    r0 = P.PROP_HUB_D / 2 - 1.0
    rs = r0 + (R - r0) * np.sin(np.linspace(0, 1, 40) * math.pi / 2) * 0.998
    rings = []
    for r in rs:
        c = aero.prop_chord(r / R)
        beta = aero.prop_beta(r)
        t = P.PROP_T_ROOT + (P.PROP_T_TIP - P.PROP_T_ROOT) * (r - r0) / (R - r0)
        t = min(t, 0.45 * c)
        p = plate_section(c, t, P.PROP_CAMBER, 0.5, n_side=16, n_cap=4)
        u = p[:, 0] - 0.50 * c
        v = p[:, 1]
        ec = np.array([math.sin(beta), -math.cos(beta), 0.0])
        en = np.array([-math.cos(beta), -math.sin(beta), 0.0])
        pts = np.outer(u, ec) + np.outer(v, en) + np.array([0, 0, r])
        rings.append(pts)
    blade = loft(rings)
    blade = blade ^ box(-50, P.PROP_HUB_L / 2, -100, 100, -100, 100)    # ハブ後面より後ろへ出さない
    # 羽根の向き(y-z 面で +y から測った角)。2 枚: 90°・270°、3 枚: 120°・240°・0°
    B = P.PROP_BLADES
    off = 180.0 - 180.0 / B - 90.0
    blades = None
    for k in range(B):
        bk = blade.transform(geom.affine(geom.rot_matrix('x', off + 360.0 * k / B)))
        blades = bk if blades is None else blades + bk
    # ハブ: 後ろからボスにかぶさる穴 → 穴の底(ボスの先端に当たる。中央にゴムの穴)→ ゴム室 → 前部(スピナーがはまる)。
    # ゴムの輪は前部を横切るピンに掛ける。ピンの両端はスピナーのスカートでふさがれて抜けない
    HL, HR = P.PROP_HUB_L, P.PROP_HUB_D / 2
    r_sp = HR - P.PROP_SPINNER_T - P.FIT
    xf = -HL / 2 - P.PROP_HUB_SPIGOT
    hub = cyl_between((HL / 2, 0, 0), (-HL / 2, 0, 0), HR, 64)
    hub += cyl_between((-HL / 2 + 0.01, 0, 0), (xf, 0, 0), r_sp, 64)
    pr = blades + hub
    r_so = D['PLUG_BOSS_D'] / 2 + P.PROP_JOURNAL_CLR
    x_bot = HL / 2 - P.PROP_SOCKET_DEPTH
    pr -= cyl_between((HL / 2 + 1, 0, 0), (x_bot, 0, 0), r_so, 64)
    pr -= cyl_between((HL / 2 + 0.01, 0, 0), (HL / 2 - 0.4, 0, 0), r_so + 0.4, 64, r1=r_so)    # 入口の面取り
    rr = P.RUBBER_BORE_D / 2
    pr -= cyl_between((x_bot + 1, 0, 0), (xf - 1, 0, 0), rr, 64)
    pr -= cyl_between((x_bot - P.PROP_HUB_FLOOR, 0, 0), (xf - 1, 0, 0), rr + 0.3, 64)
    # ゴム掛けバーを前から落とし込む U 字の溝(左右 ±Y、ハブ前部の壁を貫通)。底はバーの断面に合わせて半円
    pr -= bar_section(xf - 1.0, xf + 0.2 + P.PROP_BAR_H, P.PROP_BAR_CLR, HR + 1)
    return pr.transform(prop_frame())


def bar_section(x_front, x_back, grow, half_len):
    """プロペラ基準座標で Y 方向に伸びる長円柱(断面: x_front〜x_back、幅 PROP_BAR_W、前後端が半円)。
    grow だけ太らせる(溝用)"""
    rw = P.PROP_BAR_W / 2 + grow
    xa, xb = x_front + P.PROP_BAR_W / 2, x_back - P.PROP_BAR_W / 2
    m = box(xa, xb, -half_len, half_len, -rw, rw)
    for xc in (xa, xb):
        m += cyl_between((xc, -half_len, 0), (xc, half_len, 0), rw, 40)
    return m


def rubber_bar():
    """ゴム掛けバー(PLA)。ゴムの張力でハブ前部の溝の底に押し付けられた位置(組立状態)"""
    HL = P.PROP_HUB_L
    xf = -HL / 2 - P.PROP_HUB_SPIGOT
    x0 = xf + 0.2 + P.PROP_BAR_CLR
    return bar_section(x0, x0 + P.PROP_BAR_H, 0.0, bar_len() / 2).transform(prop_frame())


def bar_len():
    """バーの長さ: 断面の角までハブ前部の外周(スピナーのスカートの内側)より 0.1 mm 内側に収める"""
    r_sp = P.PROP_HUB_D / 2 - P.PROP_SPINNER_T - P.FIT
    return 2 * math.sqrt((r_sp - 0.1) ** 2 - (P.PROP_BAR_W / 2) ** 2)


def spinner():
    HL, HR = P.PROP_HUB_L, P.PROP_HUB_D / 2
    xf = -HL / 2 - P.PROP_HUB_SPIGOT
    Ld = P.PROP_SPINNER_L - P.PROP_HUB_SPIGOT
    T = P.PROP_SPINNER_T
    dome = m3d.Manifold.sphere(1.0, 64).scale([Ld, HR, HR]).translate([xf, 0, 0])
    dome_in = m3d.Manifold.sphere(1.0, 64).scale([Ld - T, HR - T, HR - T]).translate([xf, 0, 0])
    front = box(xf - Ld - 1, xf, -HR - 1, HR + 1, -HR - 1, HR + 1)
    sp = (dome - dome_in) ^ front
    # スカートはハブ本体の手前 0.3 mm まで(ゴム掛けピンの両端をふさぐ)
    sp += cyl_between((xf, 0, 0), (-HL / 2 - 0.3, 0, 0), HR, 64) \
        - cyl_between((xf - 0.1, 0, 0), (-HL / 2 + 0.1, 0, 0), HR - T, 64)
    return sp.transform(prop_frame())


# =====================================================================
#  市販品・異素材(表示・干渉確認用)
# =====================================================================
def hardware():
    """市販品の形状(表示・干渉確認用)。主翼中央部を前部胴体と一体にしてねじをやめたので、今は無い"""
    return {}


def motor_envelope():
    """巻いたゴムが占める領域(S フック → ペグ)。干渉確認専用。
    ペグの手前 MOTOR_ENVELOPE_TAPER はペグに掛けた輪だけなので MOTOR_ENVELOPE_R_END まで細くする。
    前はノーズプラグのボスの後端から(ボスの中はゴム穴の中を通る)"""
    a = axis_pt(-P.PLUG_BOSS_BACK - 0.8)
    b = np.array([P.MOTOR_PEG_X, 0.0, P.MOTOR_PEG_Z])
    u = (b - a) / np.linalg.norm(b - a)
    m = b - u * P.MOTOR_ENVELOPE_TAPER
    return cyl_between(a, m, P.MOTOR_ENVELOPE_R, 32) + \
        cyl_between(m - u * 0.01, b, P.MOTOR_ENVELOPE_R, 32, r1=P.MOTOR_ENVELOPE_R_END)


WC_KEEL_BOT = None


def launch_hook_seat():
    """パチンコのゴムが掛かる点(フック根元の前面、胴体下面の 1 mm 下)"""
    xh = D['LAUNCH_HOOK_X']
    return [xh - P.LAUNCH_HOOK_LEN / 2, 0.0, fus_dims(xh)[2] - 1.0]


def build_all():
    global WC_KEEL_BOT
    front, rear = fuselage_parts()
    wc, WC_KEEL_BOT = wing_center()
    wr = wing_half_right()
    parts = {
        'fuselage_front': front + wc,
        'fuselage_rear': rear,
        'nose_plug': nose_plug(),
        'hatch': hatch(),
        'wing_right': wr,
        'wing_left': wr.mirror([0, 1, 0]),
        'propeller': propeller(),
        'spinner': spinner(),
        'rubber_bar': rubber_bar(),
        'motor_peg': motor_peg(),
        'wing_joiner_right': joiner_body('right'),
        'wing_joiner_left': joiner_body('left'),
    }
    return parts, hardware()
