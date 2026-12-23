# -*- coding: utf-8 -*-
"""
sim6dof.py のテスト(物理の基本法則とモデルの整合)

    python test_sim6dof.py        # 全テストを実行して結果を表示(pytest でも実行可)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim6dof as S    # noqa: E402

_AC = {}


def ac():
    if 'ac' not in _AC:
        _AC['ac'] = S.Airplane()
    return _AC['ac']


class NoAero(S.Airplane):
    """空気力なし(重力と慣性だけ)"""
    def forces(self, x, engaged, band, wind_E):
        aux = dict(T=0.0, Qa=0.0, Qr=0.0, V=float(np.linalg.norm(x[S.IX_VEL])), CLw=0.0,
                   alpha_w=np.zeros(int(self.is_wing.sum())), sig=np.zeros(len(self.kind)), Fband=0.0,
                   F_aero=np.zeros(3))
        return np.zeros(3), np.zeros(3), aux


def _integrate(a, x, T, dt=1e-3):
    for _ in range(int(round(T / dt))):
        x, _ = S.rk4(a, x, dt, False, None, np.zeros(3))
    return x


def test_quaternion_roundtrip():
    for e in [(0.3, -0.4, 1.2), (-1.0, 0.7, -2.5), (2.0, -1.2, 0.1)]:
        q = S.quat_from_euler(*e)
        assert abs(np.linalg.norm(q) - 1) < 1e-12
        assert np.allclose(S.quat_to_euler(q), e, atol=1e-9)
        C = S.quat_to_dcm(q)
        assert np.allclose(C @ C.T, np.eye(3), atol=1e-12)


def test_free_fall():
    """空気力なしで水平に投げると放物線(X = V0 t、落下 = g t²/2)"""
    a = NoAero()
    x = S.state_from(a, 5.0, 0, 0, 0, 0, 0, 0, 0.0, h=100.0)
    x = _integrate(a, x, 1.0)
    # 機体軸の速度は姿勢とともに回らない(ω = 0)ので、地球軸の速度 = (5, 0, g t)
    assert abs(x[0] - 5.0) < 1e-6
    assert abs(x[2] - (-100.0 + 0.5 * S.G)) < 1e-6


def test_torque_free_rotation():
    """外力なしの回転: 地球軸の角運動量と回転エネルギーが保存される"""
    a = NoAero()
    x = S.state_from(a, 0, 0, 0, 3.0, 1.0, -2.0, 0.2, 0.1, h=100.0)     # 重力は並進だけに効く

    def H(x):
        return S.quat_to_dcm(x[S.IX_Q]) @ (a.I @ x[S.IX_W])
    H0, E0 = H(x), x[S.IX_W] @ a.I @ x[S.IX_W]
    x = _integrate(a, x, 2.0, 2e-4)
    assert np.linalg.norm(H(x) - H0) / np.linalg.norm(H0) < 1e-6
    assert abs(x[S.IX_W] @ a.I @ x[S.IX_W] - E0) / E0 < 1e-6


def test_symmetry_without_prop():
    """プロペラが止まっていれば、横滑りなしの状態で横の力・ロール・ヨーはほぼ 0(左右対称)"""
    a = S.Airplane(right_thrust_deg=0.0, rudder_deg=0.0)
    x = S.state_from(a, 7.0, 0, 0.4, 0, 0, 0, 0, 0.0, Om=0.0, eps=0.05)
    F, M, _ = a.forces(x, False, None, np.zeros(3))
    qS = 0.5 * S.RHO * 49 * a.S
    assert abs(F[1]) / qS < 1e-3
    assert abs(M[0]) / (qS * a.b) < 1e-3 and abs(M[2]) / (qS * a.b) < 1e-3


def test_static_stability_signs():
    """縦安定(Cmα < 0)、方向安定(Cnβ > 0)、上反角効果(Clβ < 0)"""
    a = ac()
    tr = S.trim_glide(a)
    V, al, th = tr['V'], tr['alpha'], tr['theta']

    def M(da=0.0, b=0.0):
        x = S.state_from(a, V * math.cos(al + da) * math.cos(b), V * math.sin(b), V * math.sin(al + da) * math.cos(b),
                         0, 0, 0, 0, th + da, tr['x'][S.IX_OM], tr['x'][S.IX_EPS])
        return a.forces(x, False, None, np.zeros(3))[1]
    d = 0.02
    assert M(d)[1] - M(-d)[1] < 0
    assert M(b=d)[2] - M(b=-d)[2] > 0
    assert M(b=d)[0] - M(b=-d)[0] < 0


def test_trim_matches_aero_py():
    a = ac()
    tr = S.trim_glide(a)
    t = a.R['trim']
    assert tr['res'] < 1e-8
    # 差の大部分は止まったプロペラの抗力の扱いの違い(滑空時の抗力の約 4 割)。直径 120 で 速度 -5.3 %・L/D +6.5 %
    assert abs(tr['V'] / t['V'] - 1) < 0.07
    assert abs(tr['LD'] / t['LD'] - 1) < 0.08


def test_trimmed_glide_is_steady():
    """釣り合いの状態から 3 s 飛ばしても速度・経路角が変わらない(縦の釣り合いの確認なので左右対称の設定で。
    ライトスラストがあると、止まったプロペラの抗力が推力線に沿って働き、ゆっくり旋回に入る)"""
    a = S.Airplane(right_thrust_deg=0.0)
    tr = S.trim_glide(a)
    x = tr['x'].copy()
    for _ in range(1500):
        x, _ = S.rk4(a, x, 2e-3, False, None, np.zeros(3))
    V = np.linalg.norm(x[S.IX_VEL])
    vE = S.quat_to_dcm(x[S.IX_Q]) @ x[S.IX_VEL]
    gam = math.atan2(-vE[2], math.hypot(vE[0], vE[1]))
    assert abs(V / tr['V'] - 1) < 0.01
    assert abs(gam - tr['gamma']) < math.radians(0.3)


def test_all_modes_stable():
    md, A, full = S.modes(ac(), S.trim_glide(ac()))
    assert all(l.real < 0 for _, l in md)
    assert all(l.real < 0 for l in full)


def test_band_calibration():
    a = ac()
    r = S.simulate(a, 9.5, 15.0, 10.0, t_end=0.3, stop_after_release=True)
    assert abs(r['V_release'] - 9.5) < 0.05


def test_rubber_energy_budget():
    """プロペラを止めたまま(V = 0)回したときの軸仕事 = ゴムの蓄積エネルギー(フリーホイールが外れる分を除く)"""
    a = ac()
    rub = a.rub
    N = rub.N_wind
    Om = 0.0
    W = 0.0
    dt = 1e-3
    while rub.torque(N) >= a.Q_dis:
        Q = rub.torque(N)
        _, Qa = a.prop.perf(0.0, Om / (2 * math.pi))
        Om = max(Om + (Q - Qa) / a.Ip * dt, 0.0)
        W += Q * Om * dt
        N -= Om / (2 * math.pi) * dt
    from aero import f_energy, F_INT
    E_left = rub.E_max * f_energy(N / rub.N_max) / F_INT
    assert abs(W - (rub.E_wind - E_left)) / rub.E_wind < 0.02


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
            ok += 1
        except AssertionError as e:
            print(f'FAIL  {name}  {e}')
    print(f'{ok}/{len(tests)} 合格')
    sys.exit(0 if ok == len(tests) else 1)
