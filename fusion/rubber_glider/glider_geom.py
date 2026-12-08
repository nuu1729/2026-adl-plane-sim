# -*- coding: utf-8 -*-
"""
共通ジオメトリ定義(純 Python。Fusion にも numpy にも依存しない)

    Fusion スクリプトはこれを使って B-Rep を作り、シミュレーションは同じ定義から
    質量分布と渦格子(VLM)を作る。形の定義はここ 1 か所だけにある。

胴体は「XZ 面の凸多角形・円を Y 方向に押し出したもの」の足し引きだけで表せるので、
body_ops() がその手順(追加/切除のリスト)を返す。
"""
import math


def _rot_y(x, z, deg):
    """Y 軸まわりの回転(+deg で前縁が上がる = 後ろ(+X)が下がる)"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return x * c + z * s, -x * s + z * c


class Geom:
    def __init__(self, P):
        self.P = P
        d = P.derived()
        self.HT_LE_X = d['HT_LE_X']
        self.CAMBER_H = d['WING_CAMBER_H']
        c, h = P.WING_CHORD, self.CAMBER_H
        if h > 1e-9:
            self.ARC_R = (c * c / 4 + h * h) / (2 * h)       # 前縁・後縁・中央 +h を通る円弧
            self.ARC_CZ = h - self.ARC_R
        else:
            self.ARC_R = None
            self.ARC_CZ = None

    # -----------------------------------------------------------------
    #  主翼・水平尾翼のローカル座標 → 組立座標
    #   ローカル: 原点 = 翼根前縁(翼弦線上)、X = 翼弦方向、Z = 上
    # -----------------------------------------------------------------
    def wing_local_dihedral(self, x, y, z):
        """翼根を軸に左右を上反角だけ持ち上げる(ローカル座標のまま)"""
        g = math.radians(self.P.WING_DIHEDRAL_DEG) * (1 if y >= 0 else -1)
        c, s = math.cos(g), math.sin(g)
        return x, y * c - z * s, y * s + z * c

    def wing_to_asm(self, x, y, z):
        P = self.P
        x2, z2 = _rot_y(x, z, P.WING_INCIDENCE_DEG)
        return x2 + P.WING_LE_X, y, z2 + P.WING_Z

    def tail_to_asm(self, x, y, z):
        P = self.P
        x2, z2 = _rot_y(x, z, P.HT_INCIDENCE_DEG)
        return x2 + self.HT_LE_X, y, z2 + P.HT_Z

    # -----------------------------------------------------------------
    #  翼の形
    # -----------------------------------------------------------------
    def camber_z(self, x):
        """主翼キャンバー線(円弧)の高さ。ローカル X は 0..翼弦"""
        if self.ARC_R is None:
            return 0.0
        c = self.P.WING_CHORD
        dx = x - c / 2
        return self.ARC_CZ + math.sqrt(max(self.ARC_R ** 2 - dx * dx, 0.0))

    @staticmethod
    def planform_le(y, span, r):
        """前縁の X(翼端の前縁側だけ半径 r で丸める)"""
        ay = abs(y)
        y0 = span / 2 - r
        if r <= 0 or ay <= y0:
            return 0.0
        dy = min(ay - y0, r)
        return r - math.sqrt(max(r * r - dy * dy, 0.0))

    # -----------------------------------------------------------------
    #  胴体
    # -----------------------------------------------------------------
    def boom_bottom(self, x):
        P = self.P
        return -(P.BOOM_H_FRONT + (P.BOOM_H_REAR - P.BOOM_H_FRONT) * x / P.BODY_LEN)

    def body_ops(self):
        """胴体の作り方: [(op, shape, y0, y1, name)]、op は 'add' / 'cut'。
        shape は ('poly', [(x, z), ...])(凸多角形)または ('circle', cx, cz, r)"""
        P = self.P
        L = P.BODY_LEN
        y0, y1 = -P.BODY_T / 2, P.BODY_T / 2
        Y0, Y1 = y0 - 1.0, y1 + 1.0            # 切除用(貫通)
        bb = self.boom_bottom
        ops = []

        # ブーム(上辺 Z=0 水平、下辺は先細り)
        xs = P.NOSE_CX
        ops.append(('add', ('poly', [(xs, 0.0), (L, 0.0), (L, bb(L)), (xs, bb(xs))]), y0, y1, 'boom'))
        # 機首の円盤(おもり穴を収める)
        ops.append(('add', ('circle', P.NOSE_CX, P.NOSE_CZ, P.NOSE_R), y0, y1, 'nose'))
        # 主翼台座(上辺 = 主翼の翼弦線)
        le = self.wing_to_asm(0, 0, 0)
        te = self.wing_to_asm(P.WING_CHORD, 0, 0)
        ops.append(('add', ('poly', [(le[0], -1.0), (te[0], -1.0), (te[0], te[2]), (le[0], le[2])]),
                    y0, y1, 'pylon'))
        # ゴム掛けフック
        hx0, hx1 = P.HOOK_X - P.HOOK_LEN / 2, P.HOOK_X + P.HOOK_LEN / 2
        hzb = bb(P.HOOK_X) - P.HOOK_DROP
        ops.append(('add', ('poly', [(hx0, bb(hx0) + 1.0), (hx0, hzb), (hx1, hzb), (hx1, bb(hx1) + 1.0)]),
                    y0, y1, 'hook'))
        # 垂直尾翼(厚みはベッド側 y0 にそろえる)
        ops.append(('add', ('poly', [(L - P.FIN_ROOT, -1.0), (L, -1.0), (L, P.FIN_H), (L - P.FIN_TIP, P.FIN_H)]),
                    y0, y0 + P.FIN_T, 'fin'))

        # 肉抜き(ワーレントラス状の三角穴)。主翼の下・フック・尾翼スロット付近は残す
        zone_a = (P.NOSE_CX + P.NOSE_R + 2.0, min(le[0], hx0) - 3.0)
        zone_b = (te[0] + 3.0, self.HT_LE_X - 3.0)
        for za, zb in (zone_a, zone_b):
            for tri in self.truss_holes(za, zb):
                ops.append(('cut', ('poly', tri), Y0, Y1, 'truss'))

        # おもり穴
        ops.append(('cut', ('circle', P.NOSE_CX, P.NOSE_CZ, P.BALLAST_D / 2), Y0, Y1, 'ballast_hole'))
        # フック後ろ面の V 溝(45°)と先端前側の面取り
        ops.append(('cut', ('poly', _diamond(hx1, bb(hx1) - P.HOOK_NOTCH_Z, P.HOOK_NOTCH_DEPTH)), Y0, Y1, 'hook_notch'))
        if P.HOOK_CHAMFER > 0:
            ops.append(('cut', ('poly', _diamond(hx0, hzb, P.HOOK_CHAMFER)), Y0, Y1, 'hook_chamfer'))
        # 主翼の横桟が入る切欠き(主翼ローカル座標で作って同じ変換をかける)
        clr = P.FIT_CLEARANCE
        xc = P.CROSSBAR_POS * P.WING_CHORD
        hl = (P.CROSSBAR_LEN + clr) / 2
        rect = [(xc - hl, -(P.CROSSBAR_H + clr / 2)), (xc + hl, -(P.CROSSBAR_H + clr / 2)), (xc + hl, 5.0), (xc - hl, 5.0)]
        ops.append(('cut', ('poly', [self._xz(self.wing_to_asm(x, 0, z)) for x, z in rect]), Y0, Y1, 'crossbar_notch'))
        # 水平尾翼スロット(尾翼ローカル座標で作る → 取付角がそのまま入る)
        ht = (P.HT_T + clr) / 2
        rect = [(-clr / 2, -ht), (P.HT_CHORD + clr / 2, -ht), (P.HT_CHORD + clr / 2, ht), (-clr / 2, ht)]
        ops.append(('cut', ('poly', [self._xz(self.tail_to_asm(x, 0, z)) for x, z in rect]), Y0, Y1, 'tail_slot'))
        return ops

    @staticmethod
    def _xz(p):
        return (p[0], p[2])

    def truss_holes(self, xa, xb):
        """[xa, xb] の区間に三角穴を並べる。斜材は上下フランジの間をジグザグに走る"""
        P = self.P
        if xb - xa < 8.0:
            return []
        d = P.TRUSS_WEB / 2
        f = P.TRUSS_FLANGE - d                       # 三角形を d だけ内側に縮めるので、その分を引いておく
        top = lambda x: -f
        bot = lambda x: self.boom_bottom(x) + f
        hmid = top(0) - bot((xa + xb) / 2)
        if hmid < 2.5 * P.TRUSS_WEB:
            return []
        n = max(1, int(round((xb - xa) / (1.1 * hmid))))
        xs = [xa + (xb - xa) * i / n for i in range(n + 1)]
        pts = [(x, top(x) if i % 2 == 0 else bot(x)) for i, x in enumerate(xs)]
        tris = []
        # 両端は縦の辺をもつ三角形
        tris.append([(xa, bot(xa)), pts[1], pts[0]])
        for k in range(n - 1):
            tris.append([pts[k], pts[k + 1], pts[k + 2]])
        last_on_top = (n % 2 == 0)
        corner = (xb, bot(xb)) if last_on_top else (xb, top(xb))
        tris.append([pts[n - 1], pts[n], corner])
        out = []
        for t in tris:
            s = _shrink_triangle(t, d)
            if s:
                out.append(s)
        return out


def _diamond(x, z, a):
    """中心 (x, z)、中心から頂点まで a の 45° 回転正方形"""
    return [(x + a, z), (x, z + a), (x - a, z), (x, z - a)]


def _shrink_triangle(t, d):
    """三角形の各辺を内側へ d 平行移動(内心を中心に相似縮小)。小さすぎれば None"""
    (ax, az), (bx, bz), (cx, cz) = t
    a = math.hypot(bx - cx, bz - cz)
    b = math.hypot(ax - cx, az - cz)
    c = math.hypot(ax - bx, az - bz)
    per = a + b + c
    area = abs((bx - ax) * (cz - az) - (cx - ax) * (bz - az)) / 2
    if per < 1e-9 or area < 1e-9:
        return None
    r = 2 * area / per
    if r < d + 0.6:                              # 穴の内接円半径が 0.6 mm 未満なら作らない
        return None
    ix = (a * ax + b * bx + c * cx) / per
    iz = (a * az + b * bz + c * cz) / per
    k = (r - d) / r
    return [(ix + (px - ix) * k, iz + (pz - iz) * k) for px, pz in t]


def poly_ccw(pts):
    """XZ 平面で反時計回り(X 右・Z 上)にそろえる"""
    s = 0.0
    for i in range(len(pts)):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % len(pts)]
        s += x0 * z1 - x1 * z0
    return list(pts) if s > 0 else list(reversed(pts))
