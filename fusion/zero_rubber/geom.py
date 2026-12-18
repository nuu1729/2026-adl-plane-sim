# -*- coding: utf-8 -*-
"""
形状の共通関数(CAD と空力計算の両方が使う)
    - 平面形(直線テーパー + 楕円翼端)
    - NACA 4 字系キャンバー線
    - 断面列のロフト → manifold3d ソリッド
    - 超楕円断面(胴体)
    - バイナリ STL 書き出し
"""
import math
import struct

import numpy as np

try:
    import manifold3d as m3d
except ImportError:          # 空力計算だけなら manifold3d なしでも動く
    m3d = None


# ---------------------------------------------------------------------
#  平面形
# ---------------------------------------------------------------------
def planform(eta, root_chord, taper, eta_t, ref_frac, ref_x):
    """半幅比 eta (0..1) での (前縁 x, 翼弦)。
    基準線(翼弦の ref_frac)は後退角 0。eta_t までは直線テーパー、その外は楕円的に 0 へ。
    楕円部は付け根側の傾きと接続するよう (1 - g u) を掛けて折れを消している。"""
    eta = min(max(eta, 0.0), 1.0)
    ct = root_chord * taper
    if eta <= eta_t:
        c = root_chord * (1.0 - (1.0 - taper) * eta / eta_t)
    else:
        u = (eta - eta_t) / (1.0 - eta_t)
        g = (1.0 - taper) * root_chord * (1.0 - eta_t) / (eta_t * ct)
        g = min(g, 0.9)
        c = ct * math.sqrt(max(0.0, 1.0 - u * u)) * (1.0 - g * u)
    return ref_x - ref_frac * c, c


def wing_planform(eta, P):
    return planform(eta, P.WING_ROOT_CHORD, P.WING_TAPER, P.WING_ETA_TIP, P.WING_REF_FRAC,
                    P.WING_LE_X + P.WING_REF_FRAC * P.WING_ROOT_CHORD)


def ht_planform(eta, P):
    return planform(eta, P.HT_ROOT_CHORD, P.HT_TAPER, P.HT_ETA_TIP, P.HT_REF_FRAC,
                    P.HT_LE_X + P.HT_REF_FRAC * P.HT_ROOT_CHORD)


def area_mac(pf, semi_span, n=2000):
    """平面形関数 pf(eta)->(x_le, c) から 面積・平均空力翼弦・MAC 前縁 x・MAC の y を返す(両翼)"""
    eta = (np.arange(n) + 0.5) / n
    dy = semi_span / n
    xs, cs = np.array([pf(e) for e in eta]).T
    S = 2 * np.sum(cs) * dy
    mac = 2 * np.sum(cs ** 2) * dy / S
    x_mac = 2 * np.sum(xs * cs) * dy / S
    y_mac = 2 * np.sum(eta * semi_span * cs) * dy / S
    return S, mac, x_mac, y_mac


# ---------------------------------------------------------------------
#  キャンバー線
# ---------------------------------------------------------------------
def camber(xc, m, p):
    """NACA 4 字系の平均キャンバー線(翼弦比 xc -> 高さ比, 傾き)"""
    xc = np.asarray(xc, float)
    if m <= 0:
        return np.zeros_like(xc), np.zeros_like(xc)
    yc = np.where(xc < p, m / p ** 2 * (2 * p * xc - xc ** 2),
                  m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc ** 2))
    dy = np.where(xc < p, 2 * m / p ** 2 * (p - xc), 2 * m / (1 - p) ** 2 * (p - xc))
    return yc, dy


def plate_section(chord, t, m, p, n_side=28, n_cap=5):
    """キャンバー薄板の断面(前縁・後縁は半円で丸める)。(x, z) の閉じた点列(反時計回り、
    前縁 x=0、翼弦線 z=0)。点数は chord によらず一定(ロフトのため)。"""
    beta = np.linspace(0, math.pi, n_side)
    xc = 0.5 * (1 - np.cos(beta))                  # 前縁・後縁を細かく
    yc, dy = camber(xc, m, p)
    x = xc * chord
    z = yc * chord
    nx, nz = -dy / np.hypot(1, dy), 1 / np.hypot(1, dy)   # 上向き法線
    h = t / 2
    upper = np.stack([x + h * nx, z + h * nz], 1)
    lower = np.stack([x - h * nx, z - h * nz], 1)
    pts = []
    # 後縁(上)→ 前縁へ上面をたどる
    pts += list(upper[::-1][:-1])
    # 前縁の半円(上 → 前 → 下)
    a0 = math.atan2(nz[0], nx[0])
    for k in range(n_cap + 1):
        a = a0 + math.pi * k / n_cap
        pts.append((x[0] + h * math.cos(a), z[0] + h * math.sin(a)))
    # 下面を後縁へ
    pts += list(lower[1:-1])
    # 後縁の半円(下 → 後ろ → 上)
    a1 = math.atan2(-nz[-1], -nx[-1])
    for k in range(n_cap + 1):
        a = a1 + math.pi * k / n_cap
        pts.append((x[-1] + h * math.cos(a), z[-1] + h * math.sin(a)))
    pts = np.array(pts)
    # 重複点(半円の端と面の端)を除く
    keep = [0]
    for i in range(1, len(pts)):
        if np.hypot(*(pts[i] - pts[keep[-1]])) > 1e-6:
            keep.append(i)
    pts = pts[keep]
    if np.hypot(*(pts[0] - pts[-1])) < 1e-6:
        pts = pts[:-1]
    if _area2(pts) < 0:
        pts = pts[::-1]
    return pts


def _area2(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def resample_closed(pts, n):
    """閉じた点列を周長で n 点に等分割(ロフト用に点数をそろえる)"""
    p = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


# ---------------------------------------------------------------------
#  超楕円断面(胴体)
# ---------------------------------------------------------------------
def superellipse(a, zt, zb, nt, nb, n=96, yc=0.0):
    """上下で指数の違う超楕円。(y, z) の点列(反時計回り、y-z 平面を +x 側から見て)"""
    phi = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    up = s >= 0
    ex = np.where(up, 2.0 / nt, 2.0 / nb)
    y = a * np.sign(c) * np.abs(c) ** ex
    z = np.where(up, zt * np.abs(s) ** ex, zb * np.abs(s) ** ex)   # zb は負
    return np.stack([y + yc, z], 1)


def pchip(xs, ys):
    """単調区分 3 次エルミート補間(オーバーシュートしない)を返す"""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros_like(ys)
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]

    def f(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        t = (x - xs[i]) / h[i]
        h00 = (1 + 2 * t) * (1 - t) ** 2
        h10 = t * (1 - t) ** 2
        h01 = t ** 2 * (3 - 2 * t)
        h11 = t ** 2 * (t - 1)
        return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return f


# ---------------------------------------------------------------------
#  ロフト → ソリッド
# ---------------------------------------------------------------------
def loft(sections):
    """同じ点数の 3D 断面 (N,3) の列をつないで閉じたソリッドにする。
    端面は断面の平面へ投影して三角形分割する(キャンバー薄板のような非凸断面でもよい)。"""
    secs = [np.asarray(s, float) for s in sections]
    k = len(secs)
    d = secs[-1].mean(0) - secs[0].mean(0)
    # 断面の回り順を「ロフト方向に対して反時計回り」にそろえる(側面が外向きになる)
    if np.dot(newell(secs[0]), d) < 0:
        secs = [s[::-1].copy() for s in secs]
    n = len(secs[0])
    verts = np.vstack(secs)
    tris = []
    for i in range(k - 1):
        j = np.arange(n)
        a_ = i * n + j
        b_ = i * n + (j + 1) % n
        c_ = (i + 1) * n + (j + 1) % n
        d_ = (i + 1) * n + j
        tris.append(np.stack([a_, b_, c_], 1))
        tris.append(np.stack([a_, c_, d_], 1))
    for idx, sign in ((0, -1.0), (k - 1, 1.0)):
        ring = secs[idx]
        t2 = cap_triangles(ring)
        nrm = np.cross(ring[t2[:, 1]] - ring[t2[:, 0]], ring[t2[:, 2]] - ring[t2[:, 0]]).sum(0)
        if np.dot(nrm, d) * sign < 0:
            t2 = t2[:, ::-1]
        tris.append(t2 + idx * n)
    tris = np.vstack(tris)
    return to_manifold(verts, tris)


def newell(ring):
    r = np.asarray(ring, float)
    return 0.5 * np.cross(r, np.roll(r, -1, axis=0)).sum(0)


def cap_triangles(ring):
    """平面の閉じた 3D 点列を三角形分割(インデックスは ring 内)"""
    c = ring.mean(0)
    nrm = newell(ring)
    nrm /= np.linalg.norm(nrm)
    u = ring[1] - ring[0]
    u -= np.dot(u, nrm) * nrm
    if np.linalg.norm(u) < 1e-9:
        u = np.cross(nrm, [1.0, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    p2 = np.stack([(ring - c) @ u, (ring - c) @ v], 1)    # 反時計回り(nrm から見て)
    return np.asarray(m3d.triangulate([p2]), np.int64)


def signed_volume(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return np.sum(np.einsum('ij,ij->i', a, np.cross(b, c))) / 6.0


def to_manifold(verts, tris):
    mesh = m3d.Mesh(vert_properties=np.asarray(verts, np.float32),
                    tri_verts=np.asarray(tris, np.uint32))
    man = m3d.Manifold(mesh)
    if man.status() != m3d.Error.NoError:
        raise RuntimeError(f'manifold error: {man.status()}')
    return man


def extrude_xz(poly_xz, y0, y1):
    """XZ 平面の多角形を Y 方向 [y0, y1] に押し出す"""
    poly = np.asarray(poly_xz, float)
    if _area2(poly) < 0:
        poly = poly[::-1]
    a = np.column_stack([poly[:, 0], np.full(len(poly), y0), poly[:, 1]])
    b = np.column_stack([poly[:, 0], np.full(len(poly), y1), poly[:, 1]])
    return loft([a, b])


def box(x0, x1, y0, y1, z0, z1):
    return m3d.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_between(p0, p1, r, seg=24, r1=None):
    """2 点を結ぶ円柱(r1 を与えると p1 側の半径が r1 の円すい台)"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    L = np.linalg.norm(v)
    c = m3d.Manifold.cylinder(L, r, r if r1 is None else r1, seg)
    return c.transform(_frame_to(v / L, p0))


def _frame_to(axis, origin):
    """+Z を axis に向け、原点を origin に移す 3x4 行列"""
    z = axis / np.linalg.norm(axis)
    tmp = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(tmp, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.column_stack([x, y, z, origin])
    return M.tolist()


def rot_matrix(axis, deg):
    """原点まわりの回転(3x3)"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def affine(R, t=(0, 0, 0)):
    return np.column_stack([np.asarray(R, float), np.asarray(t, float)]).tolist()


# ---------------------------------------------------------------------
#  メッシュ取り出し・質量特性・STL
# ---------------------------------------------------------------------
def mesh_arrays(man):
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties, float)[:, :3]
    t = np.asarray(mesh.tri_verts, np.int64)
    return v, t


def mass_props(man, density):
    """体積 cm^3、質量 g、重心 mm、慣性テンソル(重心まわり・組立座標の軸, g·mm^2)"""
    v, t = mesh_arrays(man)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol6 = np.einsum('ij,ij->i', a, np.cross(b, c))
    vol = vol6.sum() / 6.0
    cen = ((a + b + c) * vol6[:, None]).sum(0) / (24.0 * vol)
    # 2 次モーメント ∫ r r^T dV(原点と各三角形で作る四面体の和): det(A)/120 · (Σ_i v_i v_i^T + (Σ v_i)(Σ v_i)^T)
    s = a + b + c
    C = (np.einsum('i,ij,ik->jk', vol6, a, a) + np.einsum('i,ij,ik->jk', vol6, b, b)
         + np.einsum('i,ij,ik->jk', vol6, c, c) + np.einsum('i,ij,ik->jk', vol6, s, s)) / 120.0
    C -= vol * np.outer(cen, cen)                      # 重心まわりへ
    I = (np.trace(C) * np.eye(3) - C) * density / 1000.0   # g·mm^2
    return dict(volume_cm3=vol / 1000.0, mass_g=vol / 1000.0 * density, cg=cen.tolist(),
                inertia_gmm2=I.tolist())


def write_stl(path, man):
    """1 つの Manifold、または Manifold のリスト(重なりを残したまま 1 ファイルに並べる)を書く"""
    mans = man if isinstance(man, (list, tuple)) else [man]
    tri = np.vstack([mesh_arrays(m)[0][mesh_arrays(m)[1]] for m in mans])
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln == 0] = 1
    nrm /= ln[:, None]
    with open(path, 'wb') as f:
        f.write(b'zero_rubber'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tri)))
        data = np.zeros(len(tri), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
        data['n'] = nrm
        data['v'] = tri
        f.write(data.tobytes())
