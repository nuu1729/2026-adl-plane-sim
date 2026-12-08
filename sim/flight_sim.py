# -*- coding: utf-8 -*-
"""
ゴム発射 → 滑空 の縦 3 自由度シミュレーション(x, 高さ, ピッチ)

    python flight_sim.py                      # 既定(glider_params.py の値)で計算し、図を sim/out/ に保存
    python flight_sim.py --pull 250 --angle 15
    python flight_sim.py --mass ~/Desktop/rubber_glider_out/mass_properties.json   # Fusion の実形状の質量を使う
    python flight_sim.py --tune-tail          # トリム CL が目標になる水平尾翼取付角を探す

発射の扱い
    手(アンカー)にゴムを掛け、機体を発射角の向きに PULL だけ引いて放す。ゴムはフックの V 溝に
    掛かり、アンカー方向に引く(力の作用点がフック = 重心より下なので頭上げモーメントが生じる)。
    ゴムの張力は neo-Hookean(F = n·A·E/3·(λ − 1/λ²))× 戻り効率。ゴムが自然長に戻ると外れる。
    ゴムの質量の 1/3 を発射中の付加質量とする。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glider_model as gmod  # noqa: E402
from glider_model import G, RHO  # noqa: E402


# =====================================================================
#  ゴム
# =====================================================================
class Rubber:
    def __init__(self, P):
        self.L0 = P.derived()['RUBBER_L0'] * 1e-3
        self.nA = P.RUBBER_STRANDS * P.RUBBER_WIDTH * P.RUBBER_THICK * 1e-6
        self.mu = P.RUBBER_E_MPA * 1e6 / 3
        self.eta = P.RUBBER_EFFICIENCY
        self.mass = P.RUBBER_STRANDS * self.L0 * P.RUBBER_WIDTH * P.RUBBER_THICK * 1e-6 * P.RUBBER_DENSITY * 1e3

    def force(self, length, unloading=True):
        lam = length / self.L0
        if lam <= 1:
            return 0.0
        f = self.nA * self.mu * (lam - 1 / lam ** 2)
        return f * (self.eta if unloading else 1.0)

    def energy(self, length):
        lam = length / self.L0
        e = lambda l: l * l / 2 + 1 / l
        return self.nA * self.mu * self.L0 * (e(lam) - e(1.0))


# =====================================================================
#  座標変換(世界: X 前方・H 上、機体: x 後ろ・z 上、θ: 機首上げ正)
# =====================================================================
def body_to_world(bx, bz, th):
    c, s = math.cos(th), math.sin(th)
    return -bx * c - bz * s, -bx * s + bz * c


def world_to_body(X, H, th):
    c, s = math.cos(th), math.sin(th)
    return -(X * c + H * s), -X * s + H * c


# =====================================================================
#  シミュレーション本体
# =====================================================================
def simulate(gl, pull_mm=None, angle_deg=None, t_end=40.0, dt_launch=5e-5, dt=5e-4):
    P = gl.P
    pull = (P.PULL if pull_mm is None else pull_mm) * 1e-3
    ang = math.radians(P.LAUNCH_ANGLE_DEG if angle_deg is None else angle_deg)
    rub = Rubber(P)
    cg_b = gl.cg_mm * 1e-3
    hook_b = gl.hook_point_mm() * 1e-3 - cg_b              # 重心から見たフック位置(機体軸)
    m, I = gl.mass, gl.iyy
    aero = gl.aero
    # 機体の外形で一番低くなりうる点(着地判定用): 機首・フック・尾翼
    probe_b = [np.array([P.NOSE_CX - P.NOSE_R, 0, P.NOSE_CZ]) * 1e-3 - cg_b,
               gl.hook_point_mm() * 1e-3 - cg_b + np.array([0, 0, -0.003]),
               np.array([P.BODY_LEN, 0, gl.geo.boom_bottom(P.BODY_LEN)]) * 1e-3 - cg_b]

    # 初期状態: 機体姿勢 = 発射角、フックはアンカーから (L0 + PULL) だけ後ろ
    th0 = ang
    Lr = rub.L0 + pull
    anchor = np.array([0.0, P.LAUNCH_HEIGHT * 1e-3])
    hX, hH = body_to_world(hook_b[0], hook_b[2], th0)
    hook0 = anchor - Lr * np.array([math.cos(ang), math.sin(ang)])
    cg0 = hook0 - np.array([hX, hH])
    state = np.array([cg0[0], cg0[1], th0, 0.0, 0.0, 0.0])   # X, H, θ, VX, VH, q
    E_stored = rub.energy(Lr)
    m_launch = m + rub.mass / 3

    attached = [True]

    def deriv(s, rubber_on):
        X, H, th, VX, VH, q = s
        bx, bz = world_to_body(VX, VH, th)
        F, M = aero.force(-bx, -bz, q)
        FX, FH = body_to_world(F[0], F[2], th)
        My = M[1]
        mm = m
        if rubber_on:
            rX, rH = body_to_world(hook_b[0], hook_b[2], th)
            d = anchor - np.array([X + rX, H + rH])
            L = math.hypot(d[0], d[1])
            f = rub.force(L)
            if f > 0:
                FX += f * d[0] / L
                FH += f * d[1] / L
                My += rX * f * d[1] / L - rH * f * d[0] / L
            mm = m_launch
        FH -= m * G
        return np.array([VX, VH, q, FX / mm, FH / mm, My / I])

    def rk4(s, h, on):
        k1 = deriv(s, on)
        k2 = deriv(s + h / 2 * k1, on)
        k3 = deriv(s + h / 2 * k2, on)
        k4 = deriv(s + h * k3, on)
        return s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def rubber_len(s):
        rX, rH = body_to_world(hook_b[0], hook_b[2], s[2])
        return math.hypot(anchor[0] - s[0] - rX, anchor[1] - s[1] - rH)

    rec = []
    t = 0.0
    t_release = None
    v_release = None
    lowest = None

    def record(s, t):
        X, H, th, VX, VH, q = s
        bx, bz = world_to_body(VX, VH, th)
        V = math.hypot(VX, VH)
        alpha = math.degrees(math.atan2(-bz, -bx)) if V > 0.05 else 0.0
        rec.append((t, X, H, math.degrees(th), V, alpha, math.degrees(math.atan2(VH, VX)) if V > 0.05 else 0.0,
                    math.degrees(q), 1.0 if attached[0] else 0.0))

    record(state, t)
    while t < t_end:
        on = attached[0]
        h = dt_launch if on else dt
        state = rk4(state, h, on)
        t += h
        if on and rubber_len(state) <= rub.L0:
            attached[0] = False
            t_release = t
            v_release = math.hypot(state[3], state[4])
        # 記録は 2 ms ごと(発射中は毎ステップの 1/10)
        if on or len(rec) == 0 or t - rec[-1][0] >= 2e-3 - 1e-9:
            if not on or int(round(t / h)) % 10 == 0:
                record(state, t)
        # 着地
        lowest = min(state[1] + body_to_world(p[0], p[2], state[2])[1] for p in probe_b)
        if lowest <= 0 and t > 0.05:
            record(state, t)
            break
        if abs(state[2]) > 50:                                # 異常(回り続ける)
            break
    rec = np.array(rec)
    cols = ['t', 'X', 'H', 'theta', 'V', 'alpha', 'gamma', 'q', 'rubber']
    out = {k: rec[:, i] for i, k in enumerate(cols)}
    KE = 0.5 * m * v_release ** 2 if v_release else 0.0
    out['summary'] = dict(
        mass_g=m * 1e3, rubber_energy_J=E_stored, rubber_energy_returned_J=E_stored * rub.eta,
        t_release=t_release, v_release=v_release, KE_release_J=KE,
        flight_time=float(rec[-1, 0]), distance=float(rec[-1, 1] - rec[0, 1]),
        max_height=float(rec[:, 2].max()), launch_height=float(rec[0, 2]),
        max_speed=float(rec[:, 4].max()), loops=int(abs(rec[-1, 3] - rec[0, 3]) // 360),
        theta_release=float(np.interp(t_release, rec[:, 0], rec[:, 3])) if t_release else None,
    )
    # 離脱後の「滑空への移り方」: 最大迎角・最低速度・最大経路角。最後の 1/3 の平均沈下速度
    after = rec[:, 0] > (t_release or 0) + 0.05
    if after.any():
        a = rec[after]
        out['summary'].update(alpha_max=float(np.abs(a[:, 5]).max()), v_min=float(a[:, 4].min()),
                              gamma_max=float(a[:, 6].max()))
        n = len(a)
        tail = a[2 * n // 3:]
        if len(tail) > 2 and tail[-1, 0] > tail[0, 0]:
            out['summary']['sink_end'] = float(-(tail[-1, 2] - tail[0, 2]) / (tail[-1, 0] - tail[0, 0]))
    return out


def tune_tail(P, target_cl=0.6, iters=14):
    """トリム CL が target_cl になる HT_INCIDENCE_DEG を二分法で探す"""
    lo, hi = -6.0, 6.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        P.HT_INCIDENCE_DEG = mid
        g = gmod.Glider(P)
        t = g.trim()
        if t is None:
            cl = 9.0 if g.coeffs(5.0)[2] > 0 else -9.0
        else:
            cl = t['CL']
        if cl > target_cl:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def report(gl, tr, res):
    P = gl.P
    s = res['summary']
    L = []
    L.append('=== 機体(組立状態) ===')
    L.append('質量の出どころ: ' + gl.source)
    for k, p in gl.parts.items():
        L.append('  %-7s %6.2f g   重心 x=%6.1f z=%5.1f mm' % (k, p.mass, p.cg[0], p.cg[2]))
    L.append('  おもり  %6.2f g   (機首穴 φ%.0f、鉛で満たすと %.1f g)%s' % (
        gl.ballast_g, P.BALLAST_D, gl.ballast_capacity_g,
        '' if gl.ballast_g <= gl.ballast_capacity_g else '  ※穴に入りきらない: 両面に盛るか穴を広げる'))
    L.append('  合計    %6.2f g   重心 x=%.1f mm(主翼前縁から %.0f %% 翼弦)  Iyy=%.2e kg·m²' % (
        gl.mass * 1e3, gl.cg_mm[0], (gl.cg_mm[0] - P.WING_LE_X) / P.WING_CHORD * 100, gl.iyy))
    L.append('  主翼面積 %.0f cm²  MAC %.1f mm  翼面荷重 %.1f g/dm²' % (gl.S * 1e4, gl.MAC * 1e3, gl.mass * 1e3 / (gl.S * 100)))
    L.append('  中立点 x=%.1f mm(前縁から %.0f %%)  静安定余裕 %.0f %%' % (
        gl.np_x * 1e3, (gl.np_x * 1e3 - P.WING_LE_X) / P.WING_CHORD * 100, gl.static_margin * 100))
    if tr:
        L.append('=== 定常滑空(トリム) ===')
        L.append('  迎角 %.1f°  CL %.2f  CD %.3f  L/D %.1f  速度 %.1f m/s  沈下 %.2f m/s  滑空角 %.1f°' % (
            tr['alpha'], tr['CL'], tr['CD'], tr['LD'], tr['V'], tr['sink'], tr['gamma']))
    else:
        L.append('※ -6〜16° の範囲でトリムしません(尾翼取付角を見直す: --tune-tail)')
    L.append('=== 発射(ゴム %.0f mm 引き・発射角 %.0f°) ===' % (P.PULL, P.LAUNCH_ANGLE_DEG))
    L.append('  ゴム: 自然長 %.0f mm × %d 本、断面 %.1f×%.1f mm、E=%.1f MPa → 蓄積 %.2f J、戻り %.2f J' % (
        P.derived()['RUBBER_L0'], P.RUBBER_STRANDS, P.RUBBER_WIDTH, P.RUBBER_THICK, P.RUBBER_E_MPA,
        s['rubber_energy_J'], s['rubber_energy_returned_J']))
    if s['t_release']:
        L.append('  離脱 %.0f ms 後  速度 %.1f m/s (%.0f km/h)  運動エネルギー %.2f J  離脱時の姿勢 %.1f°' % (
            s['t_release'] * 1e3, s['v_release'], s['v_release'] * 3.6, s['KE_release_J'], s['theta_release']))
    L.append('=== 飛行 ===')
    L.append('  飛行時間 %.1f s  水平距離 %.1f m  最高高度 %.1f m(発射 %.1f m)  宙返り %d 回' % (
        s['flight_time'], s['distance'], s['max_height'], s['launch_height'], s['loops']))
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mass', help='Fusion が出力した mass_properties.json')
    ap.add_argument('--ballast', type=float, help='おもり g(既定: 静安定余裕から自動)')
    ap.add_argument('--pull', type=float, help='ゴムの引き量 mm')
    ap.add_argument('--angle', type=float, help='発射角 °')
    ap.add_argument('--tune-tail', action='store_true', help='トリム CL が --target-cl になる尾翼取付角を探す')
    ap.add_argument('--target-cl', type=float, default=0.6)
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--sweep', action='store_true', help='引き量 × 発射角を振って飛行時間・距離の表を作る(数分かかる)')
    a = ap.parse_args()

    P = gmod.load_params()
    if a.pull is not None:
        P.PULL = a.pull
    if a.angle is not None:
        P.LAUNCH_ANGLE_DEG = a.angle
    if a.tune_tail:
        it = tune_tail(P, a.target_cl)
        print('トリム CL=%.2f になる水平尾翼取付角: HT_INCIDENCE_DEG = %.2f°' % (a.target_cl, it))
        print('(glider_params.py に書き込み、Fusion スクリプトを再実行すると胴体のスロット角が変わります)')
        return
    gl = gmod.Glider(P, mass_json=a.mass, ballast_g=a.ballast)
    tr = gl.trim()
    res = simulate(gl)
    text = report(gl, tr, res)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    np.savetxt(os.path.join(a.out, 'trajectory.csv'),
               np.stack([res[k] for k in ('t', 'X', 'H', 'theta', 'V', 'alpha', 'gamma', 'q', 'rubber')], 1),
               delimiter=',', header='t_s,x_m,h_m,theta_deg,V_mps,alpha_deg,gamma_deg,q_degps,rubber_attached',
               comments='', fmt='%.5f')
    if not a.no_plot:
        import plots
        plots.make_all(gl, tr, res, a.out)
        print('図を保存しました: ' + a.out)
    if a.sweep:
        pulls = [100, 150, 200, 250, 300]
        angles = [0, 10, 20, 30, 45, 60, 75]
        T = np.zeros((len(pulls), len(angles)))
        D = np.zeros_like(T)
        lines = ['pull_mm,angle_deg,flight_s,distance_m,max_height_m,v_release_mps']
        for i, p in enumerate(pulls):
            for j, an in enumerate(angles):
                r = simulate(gl, pull_mm=p, angle_deg=an)['summary']
                T[i, j], D[i, j] = r['flight_time'], r['distance']
                lines.append('%d,%d,%.2f,%.2f,%.2f,%.2f' % (p, an, r['flight_time'], r['distance'], r['max_height'],
                                                             r['v_release'] or 0))
                print('  引き %3d mm  発射角 %2d°  →  %.1f s  %.1f m' % (p, an, T[i, j], D[i, j]))
        with open(os.path.join(a.out, 'sweep.csv'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        import plots
        plots.plot_sweep(pulls, angles, T, D, a.out, mark=(P.PULL, P.LAUNCH_ANGLE_DEG))


if __name__ == '__main__':
    main()
