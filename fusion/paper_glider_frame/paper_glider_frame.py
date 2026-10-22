# -*- coding: utf-8 -*-
"""
ゴム(パチンコ)発射式・紙貼りグライダーの「骨組み」生成スクリプト
Autodesk Fusion Python API 用(Design ワークスペースで実行)

座標系(単位 mm、Fusion 内部は cm なので MM で換算)
    X : 機首(x=0) → 尾端(x=TOTAL_LEN)
    Y : 右翼方向(+Y)
    Z : 上(+Z)。胴体主桁の上面を z=0 とする

部品と組み立て
    fuselage : 2×2 主桁 + 機首おもりブロック + 主翼キー(フック付き) + 尾翼キー(ほぞ穴)
    wing     : 中央の「鞍(サドル)」を主桁に上からかぶせる。サドル内の幅広ポケットに
               胴体の主翼キー(=ほぞ)がはまり、前後位置が決まる
    h_tail   : 胴体の下に付け、上向きのほぞを尾翼キーの貫通ほぞ穴に下から差し込む
    v_tail   : 胴体の上に立て、下向きのほぞを同じほぞ穴に上から差し込む

サポート無し印刷の向き(スライサーで回転させて配置)
    fuselage : 上下反転(主桁の上面 z=0 をベッドへ)… 突起はすべて下向きに作ってある
    wing     : そのまま(下面がベッド)… リブの盛り(キャンバー)は上側だけ。
               上反角付き(既定)の場合は持ち上がった翼の下にサポートを付ける
    h_tail   : そのまま(下面がベッド)… ほぞは上向き
    v_tail   : 横倒し(側面をベッドへ)… 厚み方向に段差なし
"""

import adsk.core
import adsk.fusion
import math
import os
import traceback

# =====================================================================
#  パラメータ(単位 mm / 度)… ここを変えれば形状が追従します
# =====================================================================

# ---- 全体 ----------------------------------------------------------
TOTAL_LEN = 200.0          # 全長(= 胴体主桁の長さ)

# ---- 胴体 ----------------------------------------------------------
FUSE_W = 2.0               # 主桁の幅(Y)
FUSE_H = 2.0               # 主桁の高さ(Z)

# ---- 主翼 ----------------------------------------------------------
WING_SPAN = 300.0          # スパン
WING_CHORD = 55.0          # 翼弦
WING_LE_X = 50.0           # 主翼前縁の位置(機首から)。重心 ≒ 前縁 + 翼弦の 30〜40%
WING_DIHEDRAL_DEG = 5.0    # 上反角(片側)
WING_SPAR = 1.2            # 前縁桁・後縁桁・翼端材の断面(幅 = 高さ)
WING_RIB_W = 1.0           # リブの幅(Y)
WING_RIB_PITCH = 25.0      # リブ間隔(中心から)
WING_CAMBER = 1.5          # リブ中央の盛り量(円弧キャンバー)。0 で完全に平らな上面
WING_TIP_R = 15.0          # 翼端の角丸め半径(外形)。0 で角形
WING_PRINT_FLAT = False    # False: 上反角を付けた飛行形状で作る(印刷時はスライサーでサポートを付ける)
                           # True : 上反角 0 の平らな形で作る(サポート不要)。
                           #        印刷後にサドル脇を温めて曲げ、上反角を付ける

# ---- 水平尾翼 ------------------------------------------------------
HT_SPAN = 90.0             # スパン
HT_CHORD = 30.0            # 翼弦
HT_FRAME = 1.0             # 外周フレーム・中央リブの断面(幅 = 高さ)
HT_LE_X = TOTAL_LEN - HT_CHORD   # 前縁位置(既定: 後縁を尾端にそろえる)

# ---- 垂直尾翼 ------------------------------------------------------
VT_HEIGHT = 40.0           # 高さ
VT_ROOT = 35.0             # 根元の長さ
VT_TIP = 15.0              # 先端の長さ(前縁に後退角が付く)
VT_FRAME = 1.0             # 外周フレーム・中央リブの幅(面内)
VT_T = 1.0                 # 厚み(Y)。紙を貼る面

# ---- ゴム発射用フック ---------------------------------------------
HOOK_X = 70.0              # フック中心の位置(機首から)。重心付近
HOOK_W = 3.0               # 幅(Y)
HOOK_DROP = 5.0            # 主桁下面からの突出量
HOOK_LEN = 6.0             # 前後長さ(X)
HOOK_GROOVE_DEPTH = 1.5    # 後ろ面の V 溝(45°)の深さ。ゴムはここに掛かる
HOOK_GROOVE_Z = 2.5        # 主桁下面から V 溝中心までの距離
HOOK_CHAMFER = 1.5         # フック先端・前側の 45° 面取り(ゴムの抜けを良くする)。0 で無し

# ---- 機首おもり穴 --------------------------------------------------
BALLAST_D = 4.0            # 穴径(粘土・おもり用)
BALLAST_DEPTH = 6.0        # 穴深さ(機首先端から)
NOSE_LEN = 9.0             # 機首ブロックの長さ(X)
NOSE_W = 6.0               # 機首ブロックの幅(Y)
NOSE_H = 6.0               # 機首ブロックの高さ(Z、上面は主桁上面にそろう)

# ---- 接合部(ほぞ) --------------------------------------------------
TENON_CLEARANCE = 1.5      # ほぞ穴 = ほぞ + この値(両側合計。片側はこの半分)。
                           # 接着前提のゆるめ設定。差し込みだけで保持したい場合は 0.2〜0.3
MIN_WALL = 0.8             # 最小肉厚(ノズル 0.4mm × 2 周)
WING_KEY_LEN = 12.0        # 主翼キー(主桁の幅広部 = 主翼のほぞ)の長さ(X)
SADDLE_WALL = 1.0          # 主翼サドルの側壁厚
SADDLE_ROOF = 1.0          # 主翼サドルの天井厚
TAIL_TENON_LEN = 10.0      # 尾翼ほぞの長さ(X)
TAIL_KEY_H = 4.0           # 尾翼キーの高さ(上面は主桁上面にそろい、下へ張り出す)

# ---- 出力 ----------------------------------------------------------
COMPONENT_NAME = 'paper_glider'
EXPORT_STL = True
EXPORT_DIR = os.path.join(os.path.expanduser('~'), 'Desktop', 'glider_stl')   # STL の保存先
ARC_SEGMENTS = 8           # 翼端の 1/4 円を何分割で近似するか

PLA_DENSITY = 1.24         # g/cm^3(完成メッセージの重量目安用)

# =====================================================================
#  派生寸法(通常は変更不要)
# =====================================================================
MM = 0.1                               # mm → cm(Fusion API の内部単位)
EPS = 0.05                             # 面接触を避けるための重なり量
CLR = TENON_CLEARANCE

FUSE_TOP = 0.0                         # 主桁上面
FUSE_BOT = FUSE_TOP - FUSE_H           # 主桁下面(= 主翼の下面)

TAIL_TENON_T = VT_T                    # 尾翼ほぞの厚み(垂直尾翼の厚みと同じ → 平置き印刷で段差なし)
# 胴体キーの幅: 尾翼ほぞ穴の両側に最小肉厚が残り、主桁・フックより広いこと
KEY_W = max(TAIL_TENON_T + CLR + 2 * MIN_WALL, FUSE_W + 2 * MIN_WALL, HOOK_W)
WING_KEY_X = HOOK_X                    # 主翼キーはフックの真上(フックの土台を兼ねる)
TAIL_KEY_X = HT_LE_X + HT_CHORD / 2    # 尾翼キーは水平尾翼の翼弦中央
TAIL_KEY_LEN = TAIL_TENON_LEN + CLR + 2 * 1.0
TAIL_TENON_DEPTH = TAIL_KEY_H / 2 - 0.25   # 上下から差すほぞが中で当たらない長さ

SADDLE_W = KEY_W + CLR + 2 * SADDLE_WALL              # 主翼サドルの全幅
GROOVE_TOP = FUSE_TOP + CLR / 2                       # サドル溝の天井
ROOF_TOP = GROOVE_TOP + SADDLE_ROOF                   # サドル上面
WING_ROOT_Y = SADDLE_W / 2 - SADDLE_WALL / 2          # 翼パネルの付け根(サドル側壁に半分食い込ませる)

VT_X0 = TOTAL_LEN - VT_ROOT            # 垂直尾翼の根元前端(後縁を尾端にそろえる)


# =====================================================================
#  パラメータチェック
# =====================================================================
def check_params():
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    for name, v in (('FUSE_W', FUSE_W), ('FUSE_H', FUSE_H), ('WING_SPAR', WING_SPAR),
                    ('WING_RIB_W', WING_RIB_W), ('HT_FRAME', HT_FRAME),
                    ('VT_FRAME', VT_FRAME), ('VT_T', VT_T),
                    ('SADDLE_WALL', SADDLE_WALL), ('SADDLE_ROOF', SADDLE_ROOF)):
        need(v >= MIN_WALL, '%s=%.2f が最小肉厚 %.2f 未満' % (name, v, MIN_WALL))
    need(NOSE_W - BALLAST_D >= 2 * MIN_WALL and NOSE_H - BALLAST_D >= 2 * MIN_WALL,
         '機首ブロックが小さく、おもり穴の周りの肉厚が足りません')
    need(NOSE_LEN - BALLAST_DEPTH >= MIN_WALL, 'おもり穴が深すぎます(NOSE_LEN を伸ばす)')
    need(NOSE_H > FUSE_H, 'NOSE_H は FUSE_H より大きくしてください')
    need(HOOK_GROOVE_Z + HOOK_GROOVE_DEPTH < HOOK_DROP, 'フックの V 溝が先端からはみ出します')
    need(HOOK_LEN - HOOK_GROOVE_DEPTH - HOOK_CHAMFER >= MIN_WALL, 'フックが細すぎます')
    need(abs(HOOK_X - WING_KEY_X) + HOOK_LEN / 2 <= WING_KEY_LEN / 2, 'フックが主翼キーからはみ出します')
    le, te = WING_LE_X, WING_LE_X + WING_CHORD
    need(le + 1 <= WING_KEY_X - (WING_KEY_LEN + CLR) / 2 and WING_KEY_X + (WING_KEY_LEN + CLR) / 2 <= te - 1,
         '主翼キー(フック位置)が主翼の翼弦の範囲に入っていません')
    need(WING_TIP_R <= WING_CHORD / 2, 'WING_TIP_R は翼弦の半分以下にしてください')
    need(WING_SPAN / 2 - WING_TIP_R > WING_ROOT_Y + WING_RIB_PITCH, '主翼スパンが小さすぎます')
    need(HT_LE_X + 1 <= TAIL_KEY_X - TAIL_KEY_LEN / 2 and TAIL_KEY_X + TAIL_KEY_LEN / 2 <= min(TOTAL_LEN, HT_LE_X + HT_CHORD) - 1,
         '尾翼キーが水平尾翼の翼弦/胴体の範囲に入っていません')
    need(VT_X0 + VT_FRAME <= TAIL_KEY_X - TAIL_TENON_LEN / 2 and TAIL_KEY_X + TAIL_TENON_LEN / 2 <= TOTAL_LEN - VT_FRAME,
         '垂直尾翼のほぞが根元の範囲に入っていません')
    need(TAIL_TENON_DEPTH >= 1.0, 'TAIL_KEY_H を大きくしてください(ほぞが浅すぎます)')
    need(VT_TIP + 2 * VT_FRAME <= VT_ROOT, 'VT_TIP が VT_ROOT より長すぎます')
    return errs


# =====================================================================
#  形状ユーティリティ(TemporaryBRepManager で一時ボディを作って合成)
# =====================================================================
def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _pt(p):
    return adsk.core.Point3D.create(p[0] * MM, p[1] * MM, p[2] * MM)


def _vec(v):
    return adsk.core.Vector3D.create(v[0], v[1], v[2])


class Geo:
    """mm 単位で一時ボディを作るヘルパー"""

    def __init__(self):
        self.t = adsk.fusion.TemporaryBRepManager.get()

    # 軸に平行な直方体 [x0,x1]×[y0,y1]×[z0,z1]
    def box(self, x0, x1, y0, y1, z0, z1):
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        z0, z1 = min(z0, z1), max(z0, z1)
        return self.obox(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                         (1, 0, 0), (0, 1, 0), x1 - x0, y1 - y0, z1 - z0)

    # 任意方向の直方体(高さ方向 = ldir × wdir)
    def obox(self, center, ldir, wdir, length, width, height):
        obb = adsk.core.OrientedBoundingBox3D.create(
            _pt(center), _vec(ldir), _vec(wdir), length * MM, width * MM, height * MM)
        return self.t.createBox(obb)

    # 円柱(p1 → p2、半径 r)
    def cyl(self, p1, p2, r):
        return self.t.createCylinderOrCone(_pt(p1), r * MM, _pt(p2), r * MM)

    # 角材: 基準面上の中心線 p1→p2、幅 w(中心線の両側)、高さ h(up 方向へ)
    def beam(self, p1, p2, w, h, up=(0, 0, 1)):
        d = _sub(p2, p1)
        L = _len(d)
        if L < 1e-6:
            return None
        l = _mul(d, 1.0 / L)
        wdir = _cross(up, l)                       # 高さ方向 = l × wdir = up
        c = _add(_mul(_add(p1, p2), 0.5), _mul(up, h / 2))
        return self.obox(c, l, wdir, L, w, h)

    # 角材の折れ線。頂点には円柱を置いてすき間なくつなぐ
    def polyline(self, pts, w, h, up=(0, 0, 1), closed=False):
        clean = []
        for p in pts:
            if not clean or _len(_sub(p, clean[-1])) > 1e-6:
                clean.append(p)
        if closed and len(clean) > 1 and _len(_sub(clean[0], clean[-1])) < 1e-6:
            clean.pop()
        n = len(clean)
        segs = [(clean[i], clean[i + 1]) for i in range(n - 1)]
        if closed:
            segs.append((clean[-1], clean[0]))
        bodies = [self.beam(a, b, w, h, up) for a, b in segs]
        joints = clean if closed else clean[1:-1]
        bodies += [self.cyl(p, _add(p, _mul(up, h)), w / 2) for p in joints]
        return [b for b in bodies if b]

    # Y 方向に貫通する「ひし形」(正方形を 45° 回転)。V 溝・45° 面取り用
    def diamond_y(self, center, half_diag, width):
        a = half_diag * math.sqrt(2)
        s = 1 / math.sqrt(2)
        return self.obox(center, (s, 0, s), (0, 1, 0), a, width, a)

    def _bool(self, target, tool, kind):
        if not self.t.booleanOperation(target, tool, kind):
            raise RuntimeError('ブーリアン演算に失敗しました')
        return target

    def union(self, target, tool):
        return self._bool(target, tool, adsk.fusion.BooleanTypes.UnionBooleanType)

    def cut(self, target, tool):
        return self._bool(target, tool, adsk.fusion.BooleanTypes.DifferenceBooleanType)

    def intersect(self, target, tool):
        return self._bool(target, tool, adsk.fusion.BooleanTypes.IntersectionBooleanType)

    def union_all(self, bodies):
        result = bodies[0]
        for b in bodies[1:]:
            self.union(result, b)
        return result

    # 回転(角度[度]、軸ベクトル、軸上の点[mm])
    def rotate(self, body, deg, axis, origin):
        m = adsk.core.Matrix3D.create()
        m.setToRotation(math.radians(deg), _vec(axis), _pt(origin))
        if not self.t.transform(body, m):
            raise RuntimeError('回転に失敗しました')
        return body


# =====================================================================
#  胴体 fuselage
# =====================================================================
def build_fuselage(g):
    parts = []
    # 主桁(2×2 角材、上面 z=0)
    parts.append(g.box(0, TOTAL_LEN, -FUSE_W / 2, FUSE_W / 2, FUSE_BOT, FUSE_TOP))
    # 機首ブロック(おもり穴を収める。上面は主桁にそろえ下へ張り出す)
    parts.append(g.box(0, NOSE_LEN, -NOSE_W / 2, NOSE_W / 2, FUSE_TOP - NOSE_H, FUSE_TOP))
    # 主翼キー: 主桁の幅広部。主翼サドルのポケットにはまる「ほぞ」
    parts.append(g.box(WING_KEY_X - WING_KEY_LEN / 2, WING_KEY_X + WING_KEY_LEN / 2,
                       -KEY_W / 2, KEY_W / 2, FUSE_BOT, FUSE_TOP))
    # 尾翼キー: 尾翼ほぞ穴を収める幅広・下張り出し部
    parts.append(g.box(TAIL_KEY_X - TAIL_KEY_LEN / 2, TAIL_KEY_X + TAIL_KEY_LEN / 2,
                       -KEY_W / 2, KEY_W / 2, FUSE_TOP - TAIL_KEY_H, FUSE_TOP))
    # ゴム掛けフック(主翼キーの下面から下へ突出)
    hx0, hx1 = HOOK_X - HOOK_LEN / 2, HOOK_X + HOOK_LEN / 2
    hz0 = FUSE_BOT - HOOK_DROP
    parts.append(g.box(hx0, hx1, -HOOK_W / 2, HOOK_W / 2, hz0, FUSE_BOT + EPS))
    body = g.union_all(parts)

    # フック後ろ面の V 溝(ゴムは前へ引くので後ろ面に掛かる)。45° なのでサポート不要
    g.cut(body, g.diamond_y((hx1, 0, FUSE_BOT - HOOK_GROOVE_Z), HOOK_GROOVE_DEPTH, HOOK_W + 2))
    # フック先端の前側を 45° 面取り
    if HOOK_CHAMFER > 0:
        g.cut(body, g.diamond_y((hx0, 0, hz0), HOOK_CHAMFER, HOOK_W + 2))

    # 機首先端のおもり穴(φBALLAST_D × 深さ BALLAST_DEPTH、X 方向)
    zc = FUSE_TOP - NOSE_H / 2
    g.cut(body, g.cyl((-1, 0, zc), (BALLAST_DEPTH, 0, zc), BALLAST_D / 2))

    # 尾翼ほぞ穴(上下貫通)。上から垂直尾翼、下から水平尾翼のほぞが入る
    g.cut(body, g.box(TAIL_KEY_X - (TAIL_TENON_LEN + CLR) / 2, TAIL_KEY_X + (TAIL_TENON_LEN + CLR) / 2,
                      -(TAIL_TENON_T + CLR) / 2, (TAIL_TENON_T + CLR) / 2,
                      FUSE_TOP - TAIL_KEY_H - 1, FUSE_TOP + 1))
    return body


# =====================================================================
#  主翼 wing
# =====================================================================
def wing_rib(g, y):
    """翼弦方向のリブ。下面は平ら、上面は円弧で中央を WING_CAMBER だけ盛る"""
    S = WING_SPAR
    le = WING_LE_X
    xl, xr = le + S / 2, le + WING_CHORD - S / 2      # 桁の中心線まで伸ばして重ねる
    rib = g.box(xl, xr, y - WING_RIB_W / 2, y + WING_RIB_W / 2, FUSE_BOT, FUSE_BOT + S + WING_CAMBER)
    if WING_CAMBER > 0:
        c, s = WING_CHORD, WING_CAMBER
        R = (c * c / 4 + s * s) / (2 * s)             # 前縁・後縁で桁上面を通り、中央で +s となる円弧
        zt = FUSE_BOT + S
        cx, cz = le + c / 2, zt + s - R
        g.intersect(rib, g.cyl((cx, y - 1, cz), (cx, y + 1, cz), R))
    return rib


def wing_panel(g, side):
    """片翼(side=+1: 右, -1: 左)。前縁桁・後縁桁・翼端材を 1 本の折れ線で作り、リブを足す"""
    S = WING_SPAR
    le, te = WING_LE_X, WING_LE_X + WING_CHORD
    zb = FUSE_BOT
    xl, xr = le + S / 2, te - S / 2                    # 前縁桁・後縁桁の中心線
    ye = WING_SPAN / 2 - S / 2                         # 翼端材の中心線
    rc = min(max(WING_TIP_R - S / 2, 0.0), (xr - xl) / 2)   # 中心線での角丸め半径
    ys = ye - rc                                       # 桁の直線部が終わる位置

    pts = [(xl, WING_ROOT_Y), (xl, ys)]
    if rc > 0:
        cx = xl + rc                                   # 前縁側の 1/4 円
        for i in range(1, ARC_SEGMENTS + 1):
            a = math.pi - (math.pi / 2) * i / ARC_SEGMENTS
            pts.append((cx + rc * math.cos(a), ys + rc * math.sin(a)))
        cx = xr - rc                                   # 後縁側の 1/4 円
        for i in range(0, ARC_SEGMENTS + 1):
            a = math.pi / 2 - (math.pi / 2) * i / ARC_SEGMENTS
            pts.append((cx + rc * math.cos(a), ys + rc * math.sin(a)))
    else:
        pts += [(xl, ye), (xr, ye)]
    pts.append((xr, WING_ROOT_Y))
    parts = g.polyline([(x, side * y, zb) for x, y in pts], S, S)

    # リブ: 中心から WING_RIB_PITCH 間隔。サドルと翼端の丸め部には置かない
    k = 1
    while k * WING_RIB_PITCH + WING_RIB_W / 2 <= ys:
        y = k * WING_RIB_PITCH
        if y - WING_RIB_W / 2 > SADDLE_W / 2:
            parts.append(wing_rib(g, side * y))
        k += 1

    panel = g.union_all(parts)
    if not WING_PRINT_FLAT and WING_DIHEDRAL_DEG != 0:
        # 付け根の下辺を軸に翼端を持ち上げる
        g.rotate(panel, side * WING_DIHEDRAL_DEG, (1, 0, 0), (0, side * WING_ROOT_Y, zb))
    return panel


def build_wing(g):
    le, te = WING_LE_X, WING_LE_X + WING_CHORD
    # 中央サドル: 翼弦いっぱいの箱。下面 = 主翼下面 = 主桁下面
    body = g.box(le, te, -SADDLE_W / 2, SADDLE_W / 2, FUSE_BOT, ROOF_TOP)
    for side in (1, -1):
        g.union(body, wing_panel(g, side))
    # 主桁が通る溝(下面に開口、天井はブリッジで印刷)
    g.cut(body, g.box(le - 1, te + 1, -(FUSE_W + CLR) / 2, (FUSE_W + CLR) / 2, FUSE_BOT - 1, GROOVE_TOP))
    # 主翼キーが入るポケット(= ほぞ穴)。前後位置を決める
    g.cut(body, g.box(WING_KEY_X - (WING_KEY_LEN + CLR) / 2, WING_KEY_X + (WING_KEY_LEN + CLR) / 2,
                      -(KEY_W + CLR) / 2, (KEY_W + CLR) / 2, FUSE_BOT - 1, GROOVE_TOP))
    return body


# =====================================================================
#  水平尾翼 h_tail(胴体の下に付く)
# =====================================================================
def build_h_tail(g):
    w = HT_FRAME
    le, te = HT_LE_X, HT_LE_X + HT_CHORD
    zt = FUSE_TOP - TAIL_KEY_H         # 上面(尾翼キー下面に当たる)
    zb = zt - w
    xl, xr = le + w / 2, te - w / 2
    ye = HT_SPAN / 2 - w / 2
    # 外周フレーム
    parts = g.polyline([(xl, -ye, zb), (xl, ye, zb), (xr, ye, zb), (xr, -ye, zb)], w, w, closed=True)
    # 中央リブ(翼弦方向)
    parts.append(g.beam((xl, 0, zb), (xr, 0, zb), w, w))
    # ほぞ(中央リブの上に立つ板。尾翼キーのほぞ穴へ下から差す)
    parts.append(g.box(TAIL_KEY_X - TAIL_TENON_LEN / 2, TAIL_KEY_X + TAIL_TENON_LEN / 2,
                       -TAIL_TENON_T / 2, TAIL_TENON_T / 2, zb, zt + TAIL_TENON_DEPTH))
    return g.union_all(parts)


# =====================================================================
#  垂直尾翼 v_tail(胴体の上に立つ。XZ 面内の枠、厚み VT_T)
# =====================================================================
def build_v_tail(g):
    w, t = VT_FRAME, VT_T
    up = (0, 1, 0)                     # 厚み方向
    yb = -t / 2
    x0, x1 = VT_X0, VT_X0 + VT_ROOT
    z0 = FUSE_TOP                      # 根元下面 = 主桁上面
    # 外周フレームの中心線(根元前 → 根元後 → 先端後 → 先端前)
    A = (x0 + w / 2, z0 + w / 2)
    B = (x1 - w / 2, z0 + w / 2)
    C = (x1 - w / 2, z0 + VT_HEIGHT - w / 2)
    D = (x1 - VT_TIP + w / 2, z0 + VT_HEIGHT - w / 2)
    parts = g.polyline([(x, yb, z) for x, z in (A, B, C, D)], w, t, up=up, closed=True)
    # 中央リブ(高さの中央を水平に)
    zm = z0 + VT_HEIGHT / 2
    xle = A[0] + (zm - A[1]) / (D[1] - A[1]) * (D[0] - A[0])
    parts.append(g.beam((xle, yb, zm), (C[0], yb, zm), w, t, up))
    # ほぞ(根元から下へ。尾翼キーのほぞ穴へ上から差す)
    parts.append(g.box(TAIL_KEY_X - TAIL_TENON_LEN / 2, TAIL_KEY_X + TAIL_TENON_LEN / 2,
                       -TAIL_TENON_T / 2, TAIL_TENON_T / 2, z0 - TAIL_TENON_DEPTH, z0 + w))
    return g.union_all(parts)


# =====================================================================
#  Fusion への登録・STL 出力
# =====================================================================
def add_body(design, comp, temp, name):
    if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
        # パラメトリック(履歴あり)では BaseFeature の中に置く必要がある
        bf = comp.features.baseFeatures.add()
        bf.startEdit()
        comp.bRepBodies.add(temp, bf)
        bf.finishEdit()
        bf.name = name
        body = bf.bodies.item(0)
    else:
        body = comp.bRepBodies.add(temp)
    body.name = name
    return body


def export_stl(design, named_bodies):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    em = design.exportManager
    paths = []
    for name, body in named_bodies:
        path = os.path.join(EXPORT_DIR, name + '.stl')
        opt = em.createSTLExportOptions(body, path)
        opt.isBinaryFormat = True
        opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        opt.sendToPrintUtility = False
        em.execute(opt)
        paths.append(path)
    return paths


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox('Design ワークスペースを開いてから実行してください。')
            return

        errs = check_params()
        if errs:
            ui.messageBox('パラメータを見直してください:\n- ' + '\n- '.join(errs))
            return

        # 表示単位を mm に(STL も mm で出力される)
        design.fusionUnitsManager.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits

        # 実行ごとに新しいコンポーネントへまとめる。
        # 「パーツデザイン」ドキュメントはコンポーネントを追加できないので、ルートに直接作る
        occ = None
        try:
            occ = design.rootComponent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        except RuntimeError:
            pass
        if occ:
            comp = occ.component
            comp.name = COMPONENT_NAME
            occ.activate()
        else:
            comp = design.rootComponent

        g = Geo()
        temps = [
            ('fuselage', build_fuselage(g)),
            ('wing', build_wing(g)),
            ('h_tail', build_h_tail(g)),
            ('v_tail', build_v_tail(g)),
        ]
        named = [(name, add_body(design, comp, tb, name)) for name, tb in temps]
        design.activateRootComponent()
        app.activeViewport.fit()

        lines = ['骨組みを生成しました。']
        total = 0.0
        for name, body in named:
            grams = body.volume * PLA_DENSITY      # volume は cm^3
            total += grams
            lines.append('  %-9s 約 %.2f g (PLA)' % (name, grams))
        lines.append('  合計      約 %.2f g' % total)
        if WING_PRINT_FLAT:
            rise = (WING_SPAN / 2 - SADDLE_W / 2) * math.tan(math.radians(WING_DIHEDRAL_DEG))
            lines.append('')
            lines.append('主翼は平らに作っています。印刷後サドル脇を温めて曲げ、')
            lines.append('翼端を片側 約 %.1f mm 持ち上げると上反角 %.1f° になります。' % (rise, WING_DIHEDRAL_DEG))
        if EXPORT_STL:
            paths = export_stl(design, named)
            lines.append('')
            lines.append('STL を出力しました: ' + EXPORT_DIR)
            lines += ['  ' + os.path.basename(p) for p in paths]
        lines.append('')
        lines.append('印刷向き: fuselage=上下反転 / wing・h_tail=そのまま / v_tail=横倒し')
        ui.messageBox('\n'.join(lines))

    except Exception:
        if ui:
            ui.messageBox('失敗しました:\n{}'.format(traceback.format_exc()))
