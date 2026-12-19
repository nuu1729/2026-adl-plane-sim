# -*- coding: utf-8 -*-
"""
零戦型ゴム動力機 部品のソリッド生成(すべて組立状態の座標。単位 mm)

    build_all() -> (parts, hardware)
        parts    : {名前: Manifold}  光造形で作る部品
        hardware : {名前: Manifold}  市販品・異素材(カーボン棒、ピアノ線、軸受、ねじ、ばね)。表示と干渉確認用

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

    # ---- 前部: ノーズプラグの回り止め切欠き、クリック受け穴、主翼固定ねじボス ----
    # 差込口から奥をまっすぐな穴にする(ノーズプラグの差込部・後部胴体のスリーブが入るように)
    front += socket_band(0.0, P.PLUG_SPIGOT_LEN + 0.3)
    front += socket_band(sp, P.SLEEVE_LEN + 0.3)
    a0, zt0, zb0, _, _ = fus_dims(0.0)
    front -= box(-1.0, P.PLUG_KEY_LEN, -P.PLUG_KEY_W / 2, P.PLUG_KEY_W / 2, zt0 - P.FUS_T_FRONT - 1.0, zt0 + 1.0)
    xd = sp - P.SLEEVE_LEN / 2
    front -= cyl_between((xd, -40, 0), (xd, 40, 0), P.DETENT_HOLE_D / 2)
    for sx in D['SCREW_X']:
        zb = fus_dims(sx)[2]
        boss = cyl_between((sx, 0, zb - 1.0), (sx, 0, zb + P.FUS_T_FRONT + P.SCREW_BOSS_H), P.SCREW_BOSS_D / 2)
        front += boss ^ outer
        front -= cyl_between((sx, 0, zb - 3.0), (sx, 0, zb + P.FUS_T_FRONT + P.SCREW_BOSS_H - 0.6),
                             P.SCREW_PILOT_D / 2)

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

    # ---- 後部: 差込スリーブ(+ クリック突起)、ペグ穴とパッド、ハッチ開口、尾翼ピボット耳、調整ねじ穴 ----
    # スリーブは分割面の断面のまままっすぐ(先端 0.6 mm は 0.3 mm 面取りして入れやすく)
    off_o = -P.FIT
    x_tip = sp - P.SLEEVE_LEN
    s_out = straight_loft(sp, [(x_tip, off_o - 0.3), (x_tip + 0.6, off_o), (sp + 1.5, off_o)])
    s_in = straight_loft(sp, [(x_tip - 1, off_o - P.SLEEVE_T), (sp + 2.5, off_o - P.SLEEVE_T)])
    sleeve = s_out - s_in
    # 後部シェルへつなぐ帯(分割面の後ろ 1.5 mm で外皮からスリーブ内面まで)
    bridge = (outer - s_in) ^ box(sp, sp + 1.5, -50, 50, -50, 50)
    rear += sleeve + bridge
    a_s = fus_dims(sp)[0] - P.FUS_T_FRONT - P.FIT
    for sgn in (-1, 1):
        yc = sgn * (a_s + P.DETENT_H - P.DETENT_R)
        rear += m3d.Manifold.sphere(P.DETENT_R, 24).translate([xd, yc, 0])

    px, pz = P.MOTOR_PEG_X, P.MOTOR_PEG_Z
    a_p = fus_dims(px)[0]
    for sgn in (-1, 1):
        rear += cyl_between((px, sgn * (a_p - 0.6), pz), (px, sgn * (a_p + P.MOTOR_PEG_PAD_T), pz),
                            P.MOTOR_PEG_PAD_D / 2)
    rear -= cyl_between((px, -30, pz), (px, 30, pz), P.MOTOR_PEG_D / 2 + P.ROD_FIT)

    rear -= box(P.HATCH_X0, P.HATCH_X1, -P.HATCH_HALF_W, P.HATCH_HALF_W, -40, -1.5)

    hx, zp = D['HT_PIVOT_X'], ht_pivot_z()
    yl = P.HT_KEEL_W / 2 + P.FIT + P.LUG_T / 2
    for sgn in (-1, 1):
        y0, y1 = sgn * yl - P.LUG_T / 2, sgn * yl + P.LUG_T / 2
        lug = box(hx - 1.7, hx + 1.7, y0, y1, fus_dims(hx)[1] - 1.5, zp)
        lug += cyl_between((hx, y0, zp), (hx, y1, zp), 1.7, 32)
        rear += lug
    rear -= cyl_between((hx, -20, zp), (hx, 20, zp), P.HT_PIVOT_D / 2 + P.ROD_FIT)

    sx = P.HT_SCREW_X
    zb = fus_dims(sx)[2]
    z_seat = ht_screw_seat_z()
    pad = cyl_between((sx, 0, zb - 1.0), (sx, 0, zb + P.FUS_T_REAR + 0.8), 2.6)
    rear += pad ^ outer
    # ねじ頭の座ボス(胴体下面から下へ。零戦の尾輪の位置)
    rear += cyl_between((sx, 0, z_seat), (sx, 0, zb + 1.0), 2.3, 32) ^ \
        (box(sx - 5, sx + 5, -5, 5, z_seat, zb + 1.0) - fus_loft(xs_between(sx - 4, sx + 4, 1.0), lambda x: -P.FUS_T_REAR))
    rear -= cyl_between((sx, 0, z_seat - 3), (sx, 0, fus_dims(sx)[1] + 3), (P.SCREW_D + 0.3) / 2)
    return front, rear


def nose_plug():
    a0 = fus_dims(0.0)[0]
    T = P.PLUG_FACE_T
    face = cyl_between((-T, 0, 0), (0, 0, 0), a0, 64)
    # 空気取入口風の肉抜き(外周リングとボスの間、スポークを残す)
    hole = cyl_between((-T - 1, 0, 0), (1, 0, 0), a0 - P.PLUG_RING_W, 64) \
        - cyl_between((-T - 2, 0, 0), (2, 0, 0), P.PLUG_BOSS_D / 2 + 0.8, 32)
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
    # 軸受ボス(推力線に沿う)
    p_front = axis_pt(D['BOSS_FRONT_S'])
    p_back = axis_pt(-P.PLUG_BOSS_BACK)
    plug += cyl_between(p_back, p_front, P.PLUG_BOSS_D / 2, 40)
    B = P.BEARING
    plug -= cyl_between(axis_pt(D['BOSS_FRONT_S'] - B['B']), axis_pt(D['BOSS_FRONT_S'] + 1), B['D'] / 2 + 0.03, 32)
    plug -= cyl_between(axis_pt(-P.PLUG_BOSS_BACK - 1), axis_pt(D['BOSS_FRONT_S']), 0.65, 16)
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
        fl = box(px - 4, px + 4, y0, y1, -40, pz) + cyl_between((px, y0, pz), (px, y1, pz), 2.4, 32)
        h += fl ^ room
    h -= cyl_between((px, -30, pz), (px, 30, pz), P.MOTOR_PEG_D / 2 + P.ROD_FIT)
    return h


# =====================================================================
#  主翼(局所座標: 翼面内のスパン方向距離 s、翼弦方向 x、翼面に垂直 z')
# =====================================================================
M_W, P_W = P.WING_CAMBER, P.WING_CAMBER_POS
_c0 = P.WING_ROOT_CHORD


def c_lin(s):
    return _c0 * (1 - (1 - P.WING_TAPER) * (s / S_TIP) / P.WING_ETA_TIP)


_YC_SPAR = float(camber(P.SPAR_FRAC, M_W, P_W)[0])


def x_rod(s):
    return D['WING_REF_X'] - (P.WING_REF_FRAC - P.SPAR_FRAC) * c_lin(s)


def z_rod(s):
    return _YC_SPAR * c_lin(s) - P.WING_T / 2 - P.SPAR_GAP - P.SPAR_ROD_D / 2


def theta(s):
    u = min(max((abs(s) - S0) / (S_TIP - S0), 0.0), 1.0)
    return math.radians(P.WING_INCIDENCE_DEG - P.WING_WASHOUT_DEG * u)


def twist2d(pts, s):
    """局所 (x, z') 点列を桁(ねじり軸)まわりに取付角 + ねじり下げだけ回す"""
    th = theta(s)
    xr, zr = x_rod(s), z_rod(s)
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


def rod_point(s, z0):
    return to_world(np.array([[x_rod(s), z_rod(s)]]), s, z0)[0]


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


def root_profile(s):
    """付け根リブ/中央部側壁の断面(ねじり前の局所座標)。上辺 = 翼板中立面、下辺 = 平ら"""
    x_le, c = geom.wing_planform(abs(s) / S_TIP, P)
    xs = np.linspace(x_le + 1.0, x_le + c - 1.0, 30)
    top = np.array([[x, camber_z(x, s)] for x in xs])
    zb = z_rod(s) - P.SPAR_ROD_D / 2 - P.ROOT_DEPTH
    poly = np.vstack([top, [[xs[-1], zb], [xs[0], zb]]])
    return poly, zb


def pin_point(s):
    x_le, c = geom.wing_planform(abs(S0) / S_TIP, P)
    xp = x_le + P.PIN_FRAC * c
    zp = camber_z(xp, S0) - P.WING_T / 2 - 0.5 - P.PIN_D / 2
    return xp, zp


def pin_boss_poly():
    xp, zp = pin_point(S0)
    zt = camber_z(xp, S0)
    return np.array([[xp - 1.7, zp - 1.5], [xp + 1.7, zp - 1.5], [xp + 1.7, zt], [xp - 1.7, zt]])


def s_dir():
    return np.array([0.0, CG, SG])


def Z0_SHIFT():
    """s 方向の平面 n·p = S0 は z0 だけ持ち上がっているので、その分の補正(n·(0,0,z0))"""
    return _z0() * SG


def wing_half_right():
    z0 = _z0()
    s_end = S_TIP * 0.9997
    us = np.linspace(0, 1, 72)
    ss = S0 + (s_end - S0) * np.sin(us * math.pi / 2)
    plate = loft([wing_section(s, z0, P.WING_T) for s in ss])
    parts = [plate]
    # リブ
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
        top = np.array([[x, camber_z(x, si)] for x in xs])
        bot = np.stack([xs, top[:, 1] - P.WING_T / 2 - dep], 1)[::-1]
        poly = twist2d(np.vstack([top, bot]), si)
        parts.append(slab_local(poly, si - P.RIB_T / 2, si + P.RIB_T / 2, z0))
        k += 1
    # 主桁の溝(ロッド中心より少し下まで包み、下から押し込んで接着)
    r_h = P.SPAR_ROD_D / 2 + P.ROD_FIT
    s_rod_end = S0 + (P.SPAR_ROD_LEN - P.SPAR_SOCKET_LEN)
    rings = []
    for s in np.linspace(S0, s_rod_end + 1.0, 30):
        xr, zr = x_rod(s), z_rod(s)
        ztop = zr + P.SPAR_ROD_D / 2 + P.SPAR_GAP + P.WING_T / 2
        rect = np.array([[xr - r_h - P.SPAR_WALL, zr - 0.15], [xr + r_h + P.SPAR_WALL, zr - 0.15],
                         [xr + r_h + P.SPAR_WALL, ztop], [xr - r_h - P.SPAR_WALL, ztop]])
        rings.append(to_world(twist2d(rect, s), s, z0))
    parts.append(loft(rings))
    # 付け根リブ・ピンボス
    poly, _ = root_profile(S0)
    parts.append(slab_local(twist2d(poly, S0), S0, S0 + P.ROOT_RIB_T, z0))
    parts.append(slab_local(twist2d(pin_boss_poly(), S0), S0, S0 + 6.0, z0))
    w_ = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    w_ = w_.trim_by_plane(s_dir().tolist(), S0 + Z0_SHIFT())     # 付け根面(s = S0)より外だけ
    # 穴: 主桁、ピン
    w_ -= cyl_between(rod_point(S0 - 1, z0), rod_point(s_rod_end, z0), r_h, 24)
    xp, zp = twist2d(np.array([pin_point(S0)]), S0)[0]
    pa = to_world(np.array([[xp, zp]]), S0 - 1, z0)[0]
    pb = to_world(np.array([[xp, zp]]), S0 + 5.5, z0)[0]
    w_ -= cyl_between(pa, pb, P.PIN_D / 2 + P.ROD_FIT, 16)
    return w_


def wing_center_envelope(z0, keel_bot):
    """中央部のウェブを翼板の上面までに抑えるための領域(翼板中立面より下 + 翼板厚)"""
    rings = []
    for s in np.linspace(-1.5, 1.5, 3):
        x_le, c = geom.wing_planform(abs(s) / S_TIP, P)
        xs = np.linspace(x_le - 1, x_le + c + 1, 40)
        top = np.array([[x, camber_z(min(max(x, x_le), x_le + c), s) + P.CENTER_T / 2] for x in xs])
        bot = np.stack([xs, np.full(len(xs), -30.0)], 1)[::-1]
        rings.append(to_world(twist2d(np.vstack([top, bot]), s), s, z0))
    return loft(rings)


def wing_center():
    z0 = _z0()
    parts = []
    ss = np.linspace(-1.5, S0, 6)
    parts.append(loft([wing_section(s, z0, P.CENTER_T) for s in ss]))
    # 側壁(付け根リブと同じ断面を上へ伸ばし、あとで胴体形状で削る)
    poly, zb = root_profile(S0)
    wall = np.array([[poly[0, 0], zb], [poly[-3, 0], zb], [poly[-3, 0], 16.0], [poly[0, 0], 16.0]])
    parts.append(slab_local(twist2d(wall, S0), S0 - P.CENTER_WALL_T, S0, z0))
    # ロッド差込筒・ピンボス
    r_h = P.SPAR_ROD_D / 2 + P.ROD_FIT
    parts.append(cyl_between(rod_point(S0 - P.SPAR_SOCKET_LEN - 1.0, z0), rod_point(S0, z0), r_h + 0.8, 24))
    parts.append(slab_local(twist2d(pin_boss_poly(), S0), S0 - 6.0, S0, z0))
    half = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    half = half.trim_by_plane((-s_dir()).tolist(), -(S0 + Z0_SHIFT()))   # 付け根面より内側だけ
    xp, zp = twist2d(np.array([pin_point(S0)]), S0)[0]
    pa = to_world(np.array([[xp, zp]]), S0 - P.PIN_LEN / 2 - 0.5, z0)[0]
    pb = to_world(np.array([[xp, zp]]), S0 + 1, z0)[0]
    holes = cyl_between(rod_point(S0 - P.SPAR_SOCKET_LEN, z0), rod_point(S0 + 1, z0), r_h, 24) \
        + cyl_between(pa, pb, P.PIN_D / 2 + P.ROD_FIT, 16)
    holes = holes + holes.mirror([0, 1, 0])
    half = half.trim_by_plane([0, 1, 0], 0.0)
    wc = half + half.mirror([0, 1, 0])
    # 中央キール: 翼板の下に薄いウェブ(前縁〜後縁)、ねじ 2 本の位置だけ胴体下面まで届く柱
    x_le0, c0 = geom.wing_planform(0.0, P)
    sec = wing_section(0.0, z0, P.CENTER_T)
    zmin = sec[:, 2].min()
    keel_bot = zmin - 1.0
    web = box(x_le0 + 1.0, x_le0 + c0 - 1.0, -P.KEEL_W / 2, P.KEEL_W / 2, keel_bot, -6.0)
    web = web ^ wing_center_envelope(z0, keel_bot)
    wc += web
    for sx in D['SCREW_X']:
        wc += cyl_between((sx, 0, keel_bot), (sx, 0, -6.0), P.SCREW_PAD_D / 2, 32)
    # 胴体形状で削る(側壁・キールの上面が胴体下面に沿う)
    wc -= fus_outer(P.FIT * 0.5)
    wc -= holes
    for sx in D['SCREW_X']:
        wc -= cyl_between((sx, 0, -40), (sx, 0, -5), P.SCREW_CLEAR_D / 2, 20)
    return wc, keel_bot


# =====================================================================
#  尾翼
# =====================================================================
def ht_screw_keel_z():
    """取付角を付けた状態での、調整ねじ位置のキール下面の z"""
    keel_bot = ht_levels()[0]
    R = np.array(ht_frame())
    return float((R[:, :3] @ np.array([P.HT_SCREW_X, 0, keel_bot]) + R[:, 3])[2])


def ht_screw_seat_z():
    """調整ねじの頭が当たる座面の z(ねじ込みが HT_SCREW_ENGAGE になる高さ)"""
    return ht_screw_keel_z() + P.HT_SCREW_ENGAGE - P.HT_SCREW_LEN


def ht_pivot_z():
    hx = D['HT_PIVOT_X']
    return fus_dims(hx)[1] + P.HT_SPRING_GAP + 1.6


def ht_frame():
    """尾翼(水平・垂直)の局所 → 組立: ピボット軸まわりに取付角だけ回す"""
    hx, zp = D['HT_PIVOT_X'], ht_pivot_z()
    R = geom.rot_matrix('y', P.HT_INCIDENCE_DEG)
    t = np.array([hx, 0, zp]) - R @ np.array([hx, 0, zp])
    return geom.affine(R, t)


def ht_levels():
    zp = ht_pivot_z()
    keel_bot = zp - 1.6
    plate_bot = keel_bot + P.HT_KEEL_H
    return keel_bot, plate_bot, plate_bot + P.HT_T / 2, plate_bot + P.HT_T


def h_tail():
    hx, zp = D['HT_PIVOT_X'], ht_pivot_z()
    keel_bot, plate_bot, mid, top = ht_levels()
    half = P.HT_SPAN / 2
    us = np.linspace(-1, 1, 81)
    etas = np.sign(us) * np.sin(np.abs(us) * math.pi / 2) * 0.9997
    rings = []
    for e in etas:
        x_le, c = geom.ht_planform(abs(e), P)
        p = plate_section(c, P.HT_T, 0.0, 0.5, n_side=12, n_cap=4)
        rings.append(np.column_stack([p[:, 0] + x_le, np.full(len(p), e * half), p[:, 1] + mid]))
    ht = loft(rings)
    x_ref = P.HT_LE_X + P.HT_REF_FRAC * P.HT_ROOT_CHORD
    ht += box(x_ref - P.HT_STIFF_W / 2, x_ref + P.HT_STIFF_W / 2, -0.85 * half, 0.85 * half,
              plate_bot - P.HT_STIFF_DEPTH, mid)
    le0, c0 = geom.ht_planform(0.0, P)
    ht += box(le0 + 1.5, le0 + c0 - 1.5, -P.HT_KEEL_W / 2, P.HT_KEEL_W / 2, keel_bot, mid)
    ht -= cyl_between((hx, -10, zp), (hx, 10, zp), P.HT_PIVOT_D / 2 + P.ROD_FIT, 20)
    ht -= cyl_between((P.HT_SCREW_X, 0, keel_bot - 1), (P.HT_SCREW_X, 0, keel_bot + 3.9), P.SCREW_PILOT_D / 2, 16)
    t0, t1, dep = P.VT_TONGUE
    ht -= box(t0 - P.FIT, t1 + P.FIT, -P.VT_T / 2 - P.FIT, P.VT_T / 2 + P.FIT, top - dep - P.FIT, top + 1)
    return ht.transform(ht_frame())


def v_tail():
    _, _, _, zr = ht_levels()
    R0, R1, T0, T1, H = P.VT_ROOT_X0, P.VT_ROOT_X1, P.VT_TIP_X0, P.VT_TIP_X1, P.VT_HEIGHT
    outline = CS([np.array([[R0, zr], [R1, zr], [T1, zr + H], [T0, zr + H]])])
    rnd = outline.offset(-P.VT_TIP_R, m3d.JoinType.Round, 2.0, 48).offset(P.VT_TIP_R, m3d.JoinType.Round, 2.0, 48)
    # 丸めるのは上端の 2 隅だけ(付け根側の鋭角は元の形を残す)
    zc = zr + H - 1.6 * P.VT_TIP_R
    low = outline ^ CS([np.array([[R0 - 5, zr - 1], [T1 + 5, zr - 1], [T1 + 5, zc], [R0 - 5, zc]])])
    t0, t1, dep = P.VT_TONGUE
    tongue = CS([np.array([[t0, zr - dep], [t1, zr - dep], [t1, zr + 0.5], [t0, zr + 0.5]])])
    sh = rnd + low + tongue
    vt = sh.extrude(P.VT_T).transform([[1, 0, 0, 0], [0, 0, 1, -P.VT_T / 2], [0, 1, 0, 0]])
    vt += box(R0 + 1.5, R1 - 1.5, -P.VT_ROOT_W / 2, P.VT_ROOT_W / 2, zr, zr + P.VT_ROOT_H)
    return vt.transform(ht_frame())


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
    # 羽根の向き(y-z 面で +y から測った角): 羽根の間のすき間が -Y(駆動突起)に来るように並べる。
    # 2 枚: 90°・270°(すき間 0°・180°)、3 枚: 120°・240°・0°(すき間 60°・180°・300°)
    B = P.PROP_BLADES
    off = 180.0 - 180.0 / B - 90.0
    blades = None
    for k in range(B):
        bk = blade.transform(geom.affine(geom.rot_matrix('x', off + 360.0 * k / B)))
        blades = bk if blades is None else blades + bk
    slot_ang = (180.0 + 360.0 / B * (B // 2)) % 360.0       # 着脱用スリットも羽根の間へ
    HL, HR = P.PROP_HUB_L, P.PROP_HUB_D / 2
    r_sp = HR - P.PROP_SPINNER_T - P.FIT
    hub = cyl_between((HL / 2, 0, 0), (-HL / 2, 0, 0), HR, 40)
    hub += cyl_between((-HL / 2 + 0.01, 0, 0), (-HL / 2 - P.PROP_HUB_SPIGOT, 0, 0), r_sp, 40)
    # フリーホイールのドライブ突起(ハブ前面、-Y 側)
    xf = -HL / 2 - P.PROP_HUB_SPIGOT
    r_in = P.FW_SPRING['od'] / 2 + 0.3
    lug = box(xf - P.FW_LUG_H, xf + 0.01, -P.FW_ARM_R - 0.8, -r_in, -P.FW_LUG_W / 2, P.FW_LUG_W / 2)
    pr = blades + hub + lug
    # 軸穴と着脱用スリット(羽根・突起と重ならない向き。2 枚なら +Y、3 枚なら 300°)
    pr -= cyl_between((HL, 0, 0), (xf - 3, 0, 0), (P.SHAFT_D + 0.2) / 2, 16)
    pr -= box(xf - 3, HL, 0, HR + 2, -P.PROP_SLOT_W / 2, P.PROP_SLOT_W / 2).transform(
        geom.affine(geom.rot_matrix('x', slot_ang)))
    return pr.transform(prop_frame())


def spinner():
    HL, HR = P.PROP_HUB_L, P.PROP_HUB_D / 2
    xf = -HL / 2 - P.PROP_HUB_SPIGOT
    Ld = P.PROP_SPINNER_L - P.PROP_HUB_SPIGOT
    T = P.PROP_SPINNER_T
    dome = m3d.Manifold.sphere(1.0, 64).scale([Ld, HR, HR]).translate([xf, 0, 0])
    dome_in = m3d.Manifold.sphere(1.0, 64).scale([Ld - T, HR - T, HR - T]).translate([xf, 0, 0])
    front = box(xf - Ld - 1, xf, -HR - 1, HR + 1, -HR - 1, HR + 1)
    sp = (dome - dome_in) ^ front
    sp += cyl_between((xf, 0, 0), (-HL / 2 - 1.2, 0, 0), HR, 40) \
        - cyl_between((xf - 0.1, 0, 0), (-HL / 2 + 0.1, 0, 0), HR - T, 40)
    return sp.transform(prop_frame())


# =====================================================================
#  市販品・異素材(表示・干渉確認用)
# =====================================================================
def hardware():
    z0 = _z0()
    hw = {}
    # プロペラ軸: Z 曲げ(腕 + 爪)〜 S フック
    HL = P.PROP_HUB_L
    xf = -HL / 2 - P.PROP_HUB_SPIGOT          # ハブ前面(プロペラ基準座標)
    arm_x = xf - 1.0 - P.SHAFT_D / 2          # 駆動中: ばねが圧縮されて腕はハブ前面から 1.0 mm
    rs = P.SHAFT_D / 2
    loc = []
    loc.append(cyl_between((arm_x, 0, 0), (HL / 2 + D['PROP_S'] + P.SHAFT_HOOK_X - 1, 0, 0), rs, 12))
    dlt = (P.FW_LUG_W / 2 + rs + 0.2) / P.FW_ARM_R
    tip = np.array([0.0, -P.FW_ARM_R * math.cos(dlt), -P.FW_ARM_R * math.sin(dlt)])
    loc.append(cyl_between((arm_x, 0, 0), (arm_x, tip[1], tip[2]), rs, 12))
    loc.append(cyl_between((arm_x, tip[1], tip[2]), (arm_x + P.FW_TIP_LEN + rs, tip[1], tip[2]), rs, 12))
    shaft = m3d.Manifold.batch_boolean(loc, m3d.OpType.Add).transform(prop_frame())
    # S フック(推力線の後端。リング状に近似)
    hook_c = axis_pt(-P.SHAFT_HOOK_X - 1.5)
    ring = (cyl_between((0, -0.5, 0), (0, 0.5, 0), 2.5, 24) - cyl_between((0, -1, 0), (0, 1, 0), 1.5, 24))
    shaft += ring.transform(geom.affine(R_T, hook_c))
    hw['prop_shaft'] = shaft
    hw['freewheel_spring'] = (cyl_between((xf - 1.0, 0, 0), (xf, 0, 0), P.FW_SPRING['od'] / 2, 16)
                              - cyl_between((xf - 2, 0, 0), (xf + 1, 0, 0), 0.6, 12)).transform(prop_frame())
    B = P.BEARING
    hw['bearing'] = cyl_between(axis_pt(D['BOSS_FRONT_S'] - B['B']), axis_pt(D['BOSS_FRONT_S']), B['D'] / 2, 24) \
        - cyl_between(axis_pt(D['BOSS_FRONT_S'] - B['B'] - 1), axis_pt(D['BOSS_FRONT_S'] + 1), B['d'] / 2 + 0.05, 12)
    hw['washer'] = cyl_between(axis_pt(D['BOSS_FRONT_S'] + 0.01), axis_pt(D['HUB_REAR_S'] - 0.01), 1.25, 20) \
        - cyl_between(axis_pt(D['BOSS_FRONT_S'] - 1), axis_pt(D['HUB_REAR_S'] + 1), 0.6, 12)
    # 主桁ロッド・位置決めピン(左右)
    s_rod_end = S0 + (P.SPAR_ROD_LEN - P.SPAR_SOCKET_LEN)
    xp, zp = twist2d(np.array([pin_point(S0)]), S0)[0]
    for side, mir in (('right', False), ('left', True)):
        rod = cyl_between(rod_point(S0 - P.SPAR_SOCKET_LEN + 0.3, z0), rod_point(s_rod_end - 0.3, z0),
                          P.SPAR_ROD_D / 2, 16)
        pa = to_world(np.array([[xp, zp]]), S0 - P.PIN_LEN / 2, z0)[0]
        pb = to_world(np.array([[xp, zp]]), S0 + P.PIN_LEN / 2, z0)[0]
        pin = cyl_between(pa, pb, P.PIN_D / 2, 12)
        if mir:
            rod, pin = rod.mirror([0, 1, 0]), pin.mirror([0, 1, 0])
        hw[f'spar_rod_{side}'] = rod
        hw[f'wing_pin_{side}'] = pin
    a_p, px, pz = P.MOTOR_PEG_LEN / 2, P.MOTOR_PEG_X, P.MOTOR_PEG_Z
    hw['motor_peg'] = cyl_between((px, -a_p, pz), (px, a_p, pz), P.MOTOR_PEG_D / 2, 16)
    hx, zpv = D['HT_PIVOT_X'], ht_pivot_z()
    yl = P.HT_KEEL_W / 2 + P.FIT + P.LUG_T + 0.8
    hw['ht_pivot_pin'] = cyl_between((hx, -yl, zpv), (hx, yl, zpv), P.HT_PIVOT_D / 2, 12)
    # ねじ(主翼 2 本: 頭はキール下面、HT 1 本: 頭は胴体下面)
    _, keel_bot = None, None
    for i, sx in enumerate(D['SCREW_X']):
        zb = fus_dims(sx)[2]
        kb = WC_KEEL_BOT
        hw[f'wing_screw_{i + 1}'] = cyl_between((sx, 0, kb - 1.4), (sx, 0, kb), 1.9, 16) \
            + cyl_between((sx, 0, kb), (sx, 0, kb + P.WING_SCREW_LEN), P.SCREW_D / 2 - 0.25, 12)
    sx = P.HT_SCREW_X
    zb = fus_dims(sx)[2]
    zs = ht_screw_seat_z()
    hw['ht_screw'] = cyl_between((sx, 0, zs - 1.4), (sx, 0, zs), 1.9, 16) \
        + cyl_between((sx, 0, zs), (sx, 0, zs + P.HT_SCREW_LEN), P.SCREW_D / 2 - 0.25, 12)
    zt = fus_dims(sx)[1]
    kz = ht_screw_keel_z()
    hw['ht_spring_tube'] = cyl_between((sx, 0, zt + 0.05), (sx, 0, kz - 0.05), 1.5, 16) \
        - cyl_between((sx, 0, zt - 1), (sx, 0, kz + 1), 0.9, 12)
    return hw


def motor_envelope():
    """巻いたゴムが占める領域(S フック → ペグ)。干渉確認専用。
    ペグの手前 MOTOR_ENVELOPE_TAPER はペグに掛けた輪だけなので MOTOR_ENVELOPE_R_END まで細くする"""
    a = axis_pt(-P.SHAFT_HOOK_X - 4.0)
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
        'fuselage_front': front,
        'fuselage_rear': rear,
        'nose_plug': nose_plug(),
        'hatch': hatch(),
        'wing_center': wc,
        'wing_right': wr,
        'wing_left': wr.mirror([0, 1, 0]),
        'h_tail': h_tail(),
        'v_tail': v_tail(),
        'propeller': propeller(),
        'spinner': spinner(),
    }
    return parts, hardware()
