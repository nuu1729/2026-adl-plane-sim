# -*- coding: utf-8 -*-
"""
6 自由度シミュレーター(sim6dof.py)による設計検証

    python verify.py              # 全項目(並列実行で数分)→ out/sim_report.md と out/sim_*.png
    python verify.py --jobs 8     # 並列数

検証項目
    1. 釣り合い(定常滑空)と静安定: aero.py の計算と突き合わせる
    2. 動的安定(線形化した固有モード)
    3. 射出: フック位置・持ち方の誤差・射出速度と角度
    4. 推力線(ダウン・ライトスラスト)の選定
    5. 標準条件の飛行(射出 → 動力上昇 → 滑空)と aero.py の準定常推定の比較
    6. 感度(重心・尾翼取付角・方向舵・質量・抗力・巻数・風・後流モデル)
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'out')

# 標準の射出条件(推力線の選定で使った条件)
LAUNCH = dict(v0=9.5, angle=15.0, bank=10.0)
OLD_HOOK = [84.0 - 2.0, 0.0, -23.0]           # 以前の主翼中央の射出フック(重心の 8.5 mm 前・20 mm 下)


# ---------------------------------------------------------------------
#  並列実行する 1 回の飛行
# ---------------------------------------------------------------------

def span_s(ts):
    """値の範囲を「a〜b」で(丸めて同じなら 1 つ)"""
    lo, hi = f'{min(ts):.1f}', f'{max(ts):.1f}'
    return lo if lo == hi else f'{lo}〜{hi}'

def fly(job):
    import sim6dof as S
    label, over, kw, keep = job
    over = dict(over)
    retrim = over.pop('retrim', False)
    inc = None
    if retrim:
        inc = S.retrim_incidence(over)
        over['ht_incidence_deg'] = inc
    ac = S.Airplane(**over)
    t0 = time.time()
    r = S.simulate(ac, **kw)
    rec = r['rec']
    t_me = r['t_motor_end']
    pw = rec[rec[:, 0] < (t_me if t_me else 1e9)]
    i_rel = int(np.searchsorted(rec[:, 0], r['t_release'] or 0.0))
    after = rec[(rec[:, 0] > (r['t_release'] or 0)) & (rec[:, 0] < (r['t_release'] or 0) + 1.0)]
    out = dict(label=label, t=r['t_flight'], h_max=r['h_max'], t_me=t_me, h_me=r['h_motor_end'],
               range=r['range'], path=r['path'], loop=r['loop'], stall=r['sig'], n_max=r['n_max'],
               V_rel=r['V_release'], F_band=r['F_band'], q_rel=float(rec[i_rel, 18]) if len(rec) else 0,
               a_rel=float(rec[i_rel, 8]) if len(rec) else 0,
               a1_min=float(after[:, 8].min()) if len(after) else 0, a1_max=float(after[:, 8].max()) if len(after) else 0,
               phi_min=float(rec[:, 4].min()), phi_max=float(rec[:, 4].max()),
               phi_pw_min=float(pw[:, 4].min()) if len(pw) else 0,
               stall_pw=float(pw[:, 16].max()) if len(pw) else 0,
               V_min=r['V_min'], wall=time.time() - t0, mass=ac.mass * 1000, inc=inc)
    if keep:
        out['rec'] = rec
    return out


def job(label, over=None, keep=False, **kw):
    k = dict(LAUNCH)
    k.update(kw)
    return (label, over or {}, k, keep)


# ---------------------------------------------------------------------
#  静的な計算(釣り合い・安定微係数・中立点・モード)
# ---------------------------------------------------------------------
def static_checks():
    import sim6dof as S
    import params as P
    ac = S.Airplane()
    R = ac.R
    tr = S.trim_glide(ac)
    res = dict(tr=tr, R=R, ac=ac)
    x = tr['x']
    V = tr['V']
    qS = 0.5 * S.RHO * V * V * ac.S

    def FM(ac_, y):
        """静的な力とモーメント(尾翼位置の吹き下ろしは新しい迎角での定常値まで反復)"""
        eps = tr['x'][S.IX_EPS]
        for _ in range(6):
            xx = S.state_from(ac_, *y[:3], 0, 0, 0, 0, y[3], tr['x'][S.IX_OM], eps)
            F, M, aux = ac_.forces(xx, False, None, np.zeros(3))
            eps = ac_.eps_k * aux['CLw']
        return F, M

    a = tr['alpha']
    th = tr['theta']

    def at_alpha(ac_, da):
        aa = a + da
        return FM(ac_, [V * math.cos(aa), 0, V * math.sin(aa), th + da])

    d = 0.01
    Fp, Mp = at_alpha(ac, d)
    Fm, Mm = at_alpha(ac, -d)
    Cma = (Mp[1] - Mm[1]) / (2 * d) / (qS * ac.mac)
    CLa = -(Fp[2] - Fm[2]) / (2 * d) / qS
    # 横: 横滑り β
    def at_beta(b):
        xx = S.state_from(ac, V * math.cos(a) * math.cos(b), V * math.sin(b), V * math.sin(a) * math.cos(b),
                          0, 0, 0, 0, th, tr['x'][S.IX_OM], tr['x'][S.IX_EPS])
        return ac.forces(xx, False, None, np.zeros(3))[:2]
    Fbp, Mbp = at_beta(d)
    Fbm, Mbm = at_beta(-d)
    Clb = (Mbp[0] - Mbm[0]) / (2 * d) / (qS * ac.b)
    Cnb = (Mbp[2] - Mbm[2]) / (2 * d) / (qS * ac.b)
    # 中立点: 重心を後ろへ動かして Cmα = 0 になる位置
    cms = []
    for sh in (0.0, 6.0):
        a2 = S.Airplane(cg_shift_mm=sh)
        Fp, Mp = at_alpha(a2, d)
        Fm, Mm = at_alpha(a2, -d)
        cms.append((Mp[1] - Mm[1]) / (2 * d) / (qS * ac.mac))
    sh_np = -cms[0] * 6.0 / (cms[1] - cms[0])
    res.update(Cma=Cma, CLa=CLa, Clb=Clb, Cnb=Cnb, x_np=ac.cg_cad[0] + sh_np,
               sm=sh_np / (ac.mac * 1000))
    # CL 0.70 で釣り合う尾翼取付角(割線法)
    def cl_at(inc):
        return S.trim_glide(S.Airplane(ht_incidence_deg=inc))['CL']
    i0, i1 = P.HT_INCIDENCE_DEG, P.HT_INCIDENCE_DEG + 0.3
    c0, c1 = cl_at(i0), cl_at(i1)
    for _ in range(4):
        i2 = i1 + (0.70 - c1) * (i1 - i0) / (c1 - c0)
        i0, c0, i1, c1 = i1, c1, i2, cl_at(i2)
    res['i_t_sim'] = i1
    md, A, full = S.modes(ac, tr)
    res['modes'] = md
    res['full_eigs'] = full
    res['band_rel'] = S.band_rel_through_cg(ac)
    res['band_k'] = S.calibrate_band(ac, LAUNCH['v0'], LAUNCH['angle'], LAUNCH['bank'])
    return res


# ---------------------------------------------------------------------
#  図
# ---------------------------------------------------------------------
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
C1, C2, C3 = '#257de0', '#f47230', '#00b894'


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def fig_flight(nom, R, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rec = nom['rec']
    t, X, Y, h = rec[:, 0], rec[:, 1], rec[:, 2], -rec[:, 3]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle('標準条件の飛行(射出 9.5 m/s・15°・右バンク 10°、巻数 409 回)', color=INK)
    ax = axs[0]
    ax.plot(Y, X, color=C1, lw=2)
    ax.plot([0], [0], 'o', color=INK2, ms=6)
    ax.annotate('射出', (0, 0), (6, -12), textcoords='offset points', color=INK2, fontsize=9)
    ax.plot([Y[-1]], [X[-1]], 'o', color=C1, ms=8, mec='white', mew=2)
    ax.annotate('着地', (Y[-1], X[-1]), (6, 4), textcoords='offset points', color=INK2, fontsize=9)
    ax.set_aspect('equal', 'datalim')
    ax.set_xlabel('横 Y [m](+ = 射出方向の右)')
    ax.set_ylabel('射出方向 X [m]')
    ax.set_title('上から見た経路', color=INK, fontsize=11)
    _style(ax)
    ax = axs[1]
    hist = R['powered']['hist']
    ax.plot(t, h, color=C1, lw=2)
    tq = hist[:, 0]
    hq = hist[:, 7]
    t_end = tq[-1]
    tg = np.linspace(t_end, t_end + hq[-1] / R['trim']['sink'], 20)
    ax.plot(np.concatenate([tq, tg]), np.concatenate([hq, hq[-1] - (tg - t_end) * R['trim']['sink']]),
            color=C2, lw=2)
    ax.text(t[len(t) // 3], h[len(t) // 3] + 1.2, '6 自由度計算', color=INK, fontsize=9)
    ax.text(tq[-1] + 1.0, hq[-1] + 0.6, 'aero.py 準定常推定', color=INK, fontsize=9)
    if nom['t_me']:
        ax.axvline(nom['t_me'], color='#bdbdbd', lw=1, ls='--')
        ax.text(nom['t_me'] + 0.2, 0.5, 'ゴム切れ', color=INK2, fontsize=9)
    ax.set_xlabel('時間 [s]')
    ax.set_ylabel('高度 [m]')
    ax.set_ylim(bottom=0)
    ax.set_title('高度', color=INK, fontsize=11)
    _style(ax)
    ax = axs[2]
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    ax.plot(s, h, color=C1, lw=2)
    ax.set_xlabel('飛行経路に沿った水平距離 [m]')
    ax.set_ylabel('高度 [m]')
    ax.set_ylim(bottom=0)
    ax.set_title('経路に沿った高度', color=INK, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_timeseries(nom, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rec = nom['rec']
    t = rec[:, 0]
    rows = [('対気速度 [m/s]', rec[:, 7]), ('迎角 α [°]', rec[:, 8]), ('バンク角 φ [°]', rec[:, 4]),
            ('ピッチ角 θ [°]', rec[:, 5]), ('プロペラ回転数 [rev/s]', rec[:, 10]), ('推力 [gf]', rec[:, 12] / 9.81 * 1000),
            ('残り巻数 [回]', rec[:, 11])]
    fig, axs = plt.subplots(len(rows), 1, figsize=(11, 12), sharex=True)
    fig.suptitle('標準条件の飛行: 時系列', color=INK)
    for ax, (nm, y) in zip(axs, rows):
        ax.plot(t, y, color=C1, lw=1.6)
        ax.set_ylabel(nm, rotation=0, ha='right', va='center', fontsize=9)
        if nom['t_me']:
            ax.axvline(nom['t_me'], color='#bdbdbd', lw=1, ls='--')
        _style(ax)
    axs[0].text(nom['t_me'] + 0.2 if nom['t_me'] else 0, axs[0].get_ylim()[1] * 0.9, 'ゴム切れ → プロペラ停止で滑空',
                color=INK2, fontsize=9, va='top')
    axs[-1].set_xlabel('時間 [s]')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_launch(old, new, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.suptitle('射出直後 2 秒: 射出フックの位置による違い(9.5 m/s・15°)', color=INK)
    for r, c, nm in ((old, C2, '主翼中央のフック(以前)'), (new, C1, '前部胴体下面のフック(採用)')):
        rec = r['rec']
        m = rec[:, 0] <= 2.0
        axs[0].plot(rec[m, 1], -rec[m, 3], color=c, lw=2)
        axs[0].annotate(nm, (rec[m, 1][-1], -rec[m, 3][-1]), (4, 0), textcoords='offset points', color=INK, fontsize=9)
        axs[1].plot(rec[m, 0], rec[m, 5], color=c, lw=2)
        axs[1].annotate(nm, (rec[m, 0][-1], rec[m, 5][-1]), (-4, 6), textcoords='offset points', color=INK,
                        fontsize=9, ha='right')
    axs[0].set_xlabel('射出方向 X [m]')
    axs[0].set_ylabel('高度 [m]')
    axs[0].set_title('横から見た経路', color=INK, fontsize=11)
    axs[0].set_aspect('equal', 'datalim')
    axs[1].set_xlabel('時間 [s]')
    axs[1].set_ylabel('ピッチ角 θ [°]')
    axs[1].set_title('機体のピッチ角', color=INK, fontsize=11)
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------
#  まとめ
# ---------------------------------------------------------------------
def mp_g(name):
    """CAD の部品質量 g(out/mass_properties.json)"""
    with open(os.path.join(OUT, 'mass_properties.json'), encoding='utf-8') as f:
        return json.load(f)['parts'][name]['mass_g']


def yesno(b):
    return '**あり**' if b else 'なし'


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=min(20, os.cpu_count() or 4))
    a = ap.parse_args()
    t_start = time.time()
    import params as P
    import build
    build.jp_font()

    jobs = []
    # 3. 射出
    for err in (-3.0, 0.0, 3.0):
        jobs.append(job(f'hook_old_{err}', dict(hook_cad=OLD_HOOK), keep=(err == 0), aim_err=err, t_end=8,
                        band_rel=0.0))
        jobs.append(job(f'hook_new_{err}', {}, keep=(err == 0), aim_err=err, t_end=8))
    for v0 in (7.0, 9.5, 12.0):
        for ang in (0.0, 15.0, 30.0, 45.0):
            jobs.append(job(f'env_{v0}_{ang}', {}, v0=v0, angle=ang))
    # 4. 推力線
    for dt_ in (2.0, 3.0, 4.0, 5.0):
        for rt in (2.0, 3.0, 4.0, 5.0):
            jobs.append(job(f'thr_{dt_}_{rt}', dict(down_thrust_deg=dt_, right_thrust_deg=rt)))
    # 5. 標準
    jobs.append(job('nominal', {}, keep=True))
    # 6. 感度
    import aero
    RUB = aero.Rubber()
    sens = [('重心 3 mm 前(尾翼で再トリム)', dict(cg_shift_mm=-3.0, retrim=True)),
            ('重心 3 mm 後ろ(尾翼で再トリム)', dict(cg_shift_mm=3.0, retrim=True)),
            ('重心 3 mm 前(尾翼そのまま)', dict(cg_shift_mm=-3.0)), ('重心 3 mm 後ろ(尾翼そのまま)', dict(cg_shift_mm=3.0)),
            ('尾翼取付角 -0.5°(頭上げ)', dict(ht_incidence_deg=P.HT_INCIDENCE_DEG - 0.5)),
            ('尾翼取付角 +0.5°(頭下げ)', dict(ht_incidence_deg=P.HT_INCIDENCE_DEG + 0.5)),
            ('方向舵タブ +0.5°(右)', dict(rudder_deg=0.5)), ('方向舵タブ -0.5°(左)', dict(rudder_deg=-0.5)),
            ('造形部品 +10 % 重い', dict(mass_scale=1.10)), ('形状抵抗 +20 %', dict(drag_scale=1.20)),
            ('主翼最大揚力 1.15 → 0.95', dict(cl_max_wing=0.95)),
            (f'巻数 60 %({0.6 * RUB.N_max:.0f} 回)', dict(turns_frac=0.60)),
            (f'巻数 90 %({0.9 * RUB.N_max:.0f} 回)', dict(turns_frac=0.90)),
            ('向かい風 1.5 m/s', dict(wind=(-1.5, 0, 0))), ('横風 1.5 m/s(右から)', dict(wind=(0, -1.5, 0))),
            ('後流の旋回なし', dict(swirl=0.0)), ('後流の旋回 1.0', dict(swirl=1.0)),
            ('後流なし', dict(slipstream=False))]
    for nm, ov in sens:
        jobs.append(job('sens_' + nm, ov))
    for v0, ang, bank in ((9.5, 15, 0), (9.5, 25, 10), (11.0, 15, 10), (8.0, 15, 10)):
        jobs.append(job(f'sensL_{v0}_{ang}_{bank}', {}, v0=v0, angle=ang, bank=bank))

    print(f'{len(jobs)} 回の飛行を {a.jobs} 並列で計算します...')
    with Pool(a.jobs) as pool:
        async_res = pool.map_async(fly, jobs)
        st = static_checks()
        results = async_res.get()
    D = {r['label']: r for r in results}
    print(f'計算 {time.time() - t_start:.0f} s')

    R = st['R']
    tr = st['tr']
    nom = D['nominal']
    fig_flight(nom, R, os.path.join(OUT, 'sim_flight.png'))
    fig_timeseries(nom, os.path.join(OUT, 'sim_timeseries.png'))
    fig_launch(D['hook_old_0.0'], D['hook_new_0.0'], os.path.join(OUT, 'sim_launch.png'))
    np.savetxt(os.path.join(OUT, 'sim_trajectory.csv'), nom['rec'], delimiter=',',
               header=','.join(__import__('sim6dof').REC_COLS), comments='', fmt='%.5g')

    L = []
    w = L.append
    w('# 6 自由度シミュレーションによる検証(verify.py が自動生成)\n')
    w('モデルの中身は [sim6dof.py](../sim6dof.py) の先頭を参照。数値は CAD の質量特性(out/mass_properties.json)と '
      'aero.py の翼型・プロペラ・ゴムのモデルを使う。\n')
    ac = st['ac']
    I = np.diag(ac.I) * 1e6
    w(f'- 全備質量 {ac.mass * 1000:.2f} g(おもり {ac.ballast_g:.2f} g)、重心 x = {ac.cg_cad[0]:.1f} mm、z = {ac.cg_cad[2]:.1f} mm')
    w(f'- 慣性モーメント Ixx / Iyy / Izz = {I[0]:.1f} / {I[1]:.1f} / {I[2]:.1f} g·cm²(CAD の部品形状から積分)、'
      f'プロペラ回転軸まわり {ac.Ip * 1e7:.1f} g·cm²')
    w(f'- 推力線: ダウン {P.DOWN_THRUST_DEG:.0f}°・ライト {P.RIGHT_THRUST_DEG:.0f}°、水平尾翼取付角 {P.HT_INCIDENCE_DEG}°、'
      f'プロペラ {P.PROP_BLADES} 枚 直径 {P.PROP_D:.0f} ピッチ {P.PROP_PITCH:.0f}\n')

    # 1
    w('## 1. 釣り合い(定常滑空)と静安定\n')
    w('ゴムが切れた後(プロペラ停止)の直線定常滑空の釣り合いを、6 自由度モデルの力とモーメントから直接解いた結果と aero.py の比較。\n')
    w('| 項目 | sim6dof.py | aero.py | 差 |\n|---|---|---|---|')
    tA = R['trim']
    rows = [('滑空速度 m/s', tr['V'], tA['V']), ('CL', tr['CL'], tA['CL']), ('滑空比 L/D', tr['LD'], tA['LD']),
            ('沈下速度 m/s', tr['sink'], tA['sink']),
            ('揚力傾斜 CLα /rad(機体全体)', st['CLa'], R['CLa'] * (1 + 0.9 * R['St'] / R['S'] * R['CLat'] / R['CLa'] * (1 - R['deda']))),
            ('中立点 x mm', st['x_np'], R['x_np']), ('静安定余裕 %', st['sm'] * 100, R['sm'] * 100),
            ('CL 0.70 で釣り合う尾翼取付角 °', st['i_t_sim'], math.degrees(R['i_t']))]
    for nm, s, aa in rows:
        s, aa = float(s), float(aa)
        w(f'| {nm} | {s:.3f} | {aa:.3f} | {(s - aa) / abs(aa) * 100 if abs(aa) > 1e-9 else 0:+.1f} % |'
          if 'mm' not in nm and '°' not in nm else f'| {nm} | {s:.2f} | {aa:.2f} | {s - aa:+.2f} |')
    w('')
    w(f'静安定微係数(6 自由度モデル、トリム点): Cmα = {st["Cma"]:.3f} /rad(負 = 縦安定)、'
      f'Cnβ = {st["Cnb"]:+.4f} /rad(正 = 方向安定)、Clβ = {st["Clb"]:+.4f} /rad(負 = 上反角効果)。\n')
    w('- この検証で aero.py の誤りを 1 つ見つけて直した: 釣り合いの式に胴体の Munk モーメント(機体迎角 3° で Cm +0.011)が'
      '入っていなかった。修正後、必要な尾翼取付角は -1.84° → -1.46°(sim は上の表の値)になり、CAD を -1.4° に変えた。\n')

    # 2
    w('## 2. 動的安定(定常滑空まわりの固有モード)\n')
    w('| モード | 固有値 | 特性 |\n|---|---|---|')
    for nm, l in st['modes']:
        w(f'| {nm} | {l.real:+.3f} {l.imag:+.3f}j | {__import__("sim6dof").mode_text(l)} |')
    w('')
    w('すべてのモードが安定(実部が負)。スパイラルも収束するので、無操縦で滑空を続けられる。'
      'ダッチロールとフゴイドは減衰比 0.1 未満と小さく、突風の後しばらく揺れが残る(模型機として普通の値)。\n')

    # 3
    w('## 3. 射出(ゴム式パチンコ)\n')
    w(f'パチンコのゴムは自然長 200 mm を 400 mm 引き、戻り効率 0.8 の線形ばねとし、射出速度が 9.5 m/s になるよう'
      f'ばね定数を合わせた(射出角 15° で {st["band_k"]:.1f} N/m、最大張力 {nom["F_band"]:.1f} N)。'
      'フックがプロペラより後ろにあるので、張ったゴムはプロペラ面を横切り、羽根を止めている(張力が抜けるまで回転しない)とした。\n')
    w('### 3.1 射出フックの位置\n')
    w(f'採用のフックは「張力の線が重心を通る向き」(ゴムを機体軸より {abs(st["band_rel"]):.1f}° 下向き)に引く。'
      '以前のフックでは重心を通す向きが 67° 下向きになり現実的でないので、機体軸に沿って引く。'
      '持ち方の誤差は、そこから機体軸を上下にずらした角度。\n')
    w('| フック | 持ち方の誤差 | 離脱時ピッチ角速度 rad/s | 離脱時迎角 ° | 離脱後 1 s の迎角 ° | 宙返り | 8 s 間の最高高度 m |')
    w('|---|---|---|---|---|---|---|')
    for key, nm in (('hook_old', '主翼中央(以前: 重心の 8.5 mm 前・20 mm 下)'), ('hook_new', '前部胴体下面(採用: 重心の 79 mm 前・12 mm 下)')):
        for err in (-3.0, 0.0, 3.0):
            r = D[f'{key}_{err}']
            w(f'| {nm} | {err:+.0f}° | {r["q_rel"]:+.1f} | {r["a_rel"]:+.1f} | {r["a1_min"]:+.0f}〜{r["a1_max"]:+.0f} | '
              f'{yesno(r["loop"])} | {r["h_max"]:.1f} |')
    w('')
    w('主翼中央のフックでは、張力(約 10 N)の線が重心の 20 mm 下を通るため、0.06 s の射出中に強い機首上げが付いて'
      '裏返る(aero.py の「機首上げは出すぎない」という見積もりは誤りだった)。フックを重心より十分前の胴体下面に移すと、'
      '凧糸と同じく機体が張力の線にそろう向きに回るので、持ち方が ±3° ずれても安定して離れる。\n')
    w('![射出](sim_launch.png)\n')
    w('### 3.2 射出速度と射出角(推力線 4°/4°、右バンク 10°)\n')
    w('| 射出速度 m/s | 射出角 ° | 宙返り | 動力中の最大失速度 | 最高高度 m | 動力終了高度 m | 滞空 s | 経路長 m |')
    w('|---|---|---|---|---|---|---|---|')
    for v0 in (7.0, 9.5, 12.0):
        for ang in (0.0, 15.0, 30.0, 45.0):
            r = D[f'env_{v0}_{ang}']
            w(f'| {v0:.1f} | {ang:.0f} | {yesno(r["loop"])} | {r["stall_pw"]:.2f} | {r["h_max"]:.1f} | '
              f'{(r["h_me"] or 0):.1f} | {r["t"]:.1f} | {r["path"]:.0f} |')
    w('')
    w('失速度は主翼の翼素で最も失速に近いものの値(0 = 付着、1 = 完全はく離)。\n')
    t7 = max(D[f'env_7.0_{a_}']['t'] for a_ in (0.0, 15.0, 30.0, 45.0))
    w(f'**射出速度 7 m/s では、どの角度でも {t7:.0f} 秒以内に墜落する。** 射出中は羽根がゴムに止められていても、'
      'ゴムのトルクの反作用は機体を左へ回し続け、速度が低いうちは主翼のロール減衰が効かない。'
      '射出は **8〜10 m/s、射出角 0〜15°、右へ 10° 程度傾けて**放す(6 節の感度表も参照)。'
      '速すぎたり射出角が 25° 以上だったりすると、動力上昇中に失速して高度を損する'
      + ('(12 m/s・30° では宙返り)' if D['env_12.0_30.0']['loop'] else '')
      + '。\n')

    # 4
    w('## 4. 推力線(ダウン・ライトスラスト)の選定\n')
    w('標準の射出条件で、ダウンスラストとライトスラストを変えたときの滞空時間 [s](括弧内は動力中の最大の左バンク角)。'
      '方向舵タブ 0°。\n')
    rts = (2.0, 3.0, 4.0, 5.0)
    w('| ダウン \\ ライト | ' + ' | '.join(f'{x:.0f}°' for x in rts) + ' |')
    w('|---|' + '---|' * len(rts))
    for dt_ in (2.0, 3.0, 4.0, 5.0):
        cells = []
        for rt in rts:
            r = D[f'thr_{dt_}_{rt}']
            mark = '**' if (dt_, rt) == (P.DOWN_THRUST_DEG, P.RIGHT_THRUST_DEG) else ''
            cells.append(f'{mark}{r["t"]:.1f}{mark}({r["phi_pw_min"]:.0f}°)' + (' 宙返り' if r['loop'] else ''))
        w(f'| {dt_:.0f}° | ' + ' | '.join(cells) + ' |')
    w('')
    near = [D[f'thr_{d_}_{r_}']['t'] for d_ in (4.0, 5.0) for r_ in (3.0, 4.0, 5.0)]
    low = [D[f'thr_{d_}_{r_}'] for d_ in (2.0, 3.0) for r_ in (2.0, 3.0, 4.0)]
    w(f'ダウンスラストが 2〜3° では、射出後の上昇で速度が落ちたところをゴムのトルク(反作用で左へ傾ける)に負け、'
      f'左へ最大 {-min(r["phi_pw_min"] for r in low):.0f}° 傾いて高度を損する(滞空 {span_s([r["t"] for r in low])} s)。'
      f'ダウン 4〜5°・ライト 3〜5° では {min(near):.1f}〜{max(near):.1f} s とほぼ同じなので、真ん中の **4°/4° のまま**にした。'
      f'最良の値はモデル(特に後流の旋回の扱い、6 節)に左右されるので、ノーズプラグ({mp_g("nose_plug"):.1f} g)を '
      'ダウン/ライト 3°・4°・5° で刷り分けて、試験飛行で選ぶとよい。\n')

    # 5
    w('## 5. 標準条件の飛行\n')
    w(f'射出 {LAUNCH["v0"]} m/s・{LAUNCH["angle"]:.0f}°・右バンク {LAUNCH["bank"]:.0f}°、巻数 {P.WIND_FRACTION * 100:.0f} %、無風。\n')
    pwA = R['powered']
    w('| 項目 | sim6dof.py(6 自由度) | aero.py(準定常・直線) |\n|---|---|---|')
    w(f'| 動力時間 s | {nom["t_me"]:.1f} | {pwA["t_run"]:.1f} |')
    w(f'| 動力終了時の高さ m | {nom["h_me"]:.1f} | {pwA["h_end"]:.1f} |')
    w(f'| 最高高度 m | {nom["h_max"]:.1f} | {pwA["h_end"]:.1f} |')
    w(f'| 滞空時間 s | {nom["t"]:.1f} | {pwA["t_run"] + pwA["h_end"] / tA["sink"]:.1f} |')
    w(f'| 飛行経路に沿った水平距離 m | {nom["path"]:.0f} | {pwA["x_end"] + pwA["h_end"] * tA["LD"]:.0f}(直線) |')
    w(f'| 射出点から着地点までの直線距離 m | {nom["range"]:.0f} | — |')
    w(f'| 荷重倍数の最大 | {nom["n_max"]:.1f} G | — |')
    w(f'| 動力中のバンク角 | {nom["phi_pw_min"]:.0f}° 〜 | — |')
    w('')
    w('6 自由度計算でも、動力時間・到達高度・滞空時間は aero.py の準定常推定とほぼ一致した。ただし実際は旋回しながら'
      '上昇・滑空するので、**射出点から着地点までの直線距離は経路長より大幅に短い**(無風で数十 m)。'
      '「距離」を競うときは、旋回を緩くする(方向舵タブ・ライトスラストを減らす)ほど直線距離は伸びるが、'
      'トルクで傾いて失速しやすくなる。\n')
    w('![飛行](sim_flight.png)\n')
    w('![時系列](sim_timeseries.png)\n')

    # 6
    w('## 6. 感度(標準条件から 1 項目だけ変える)\n')
    w('| 変更 | 滞空 s | 最高高度 m | 動力終了高度 m | 経路長 m | 直線距離 m | 動力中の最大失速度 | 宙返り |')
    w('|---|---|---|---|---|---|---|---|')
    def row(nm, r):
        w(f'| {nm} | {r["t"]:.1f} | {r["h_max"]:.1f} | {(r["h_me"] or 0):.1f} | {r["path"]:.0f} | {r["range"]:.0f} | '
          f'{r["stall_pw"]:.2f} | {yesno(r["loop"])} |')
    row('**標準**', nom)
    for nm, _ in sens:
        r = D['sens_' + nm]
        row(nm + (f'、取付角 {r["inc"]:.2f}°' if r.get('inc') is not None else ''), r)
    for v0, ang, bank in ((9.5, 15, 0), (9.5, 25, 10), (11.0, 15, 10), (8.0, 15, 10)):
        row(f'射出 {v0} m/s・{ang}°・バンク {bank}°', D[f'sensL_{v0}_{ang}_{bank}'])
    w('')
    sv = lambda k: D['sens_' + k]
    cgF, cgA = sv('重心 3 mm 前(尾翼で再トリム)'), sv('重心 3 mm 後ろ(尾翼で再トリム)')
    w(f'- **重心**: 水平尾翼のタブで滑空を合わせ直しても(実際の調整手順。計算では取付角を変える)、3 mm 前で {cgF["t"]:.0f} s、3 mm 後ろでは動力上昇中に'
      f'ピッチが揺れて高度が伸びず {cgA["t"]:.0f} s に落ちる。設計の重心(静安定余裕 約 {st["sm"] * 100:.0f} %)がよい。'
      '合わせ直さないと、前寄りでは頭下げで沈み、後ろ寄りでは動力中に失速・宙返りする。'
      f'中立点は重心の {st["x_np"] - st["ac"].cg_cad[0]:.1f} mm 後ろなので、それより後ろの重心は静的に不安定で釣り合わない。')
    rgs = [sv(k)['range'] for k in ('方向舵タブ +0.5°(右)', '方向舵タブ -0.5°(左)')]
    w(f'- **方向舵タブ**: ±0.5° で旋回の大きさが大きく変わり、直線距離は {min(rgs):.0f}〜{max(rgs):.0f} m(標準 {nom["range"]:.0f} m)と変わる。'
      '実機では旋回の向きと大きさを見て、少しずつ合わせる。')
    t90 = [r['t'] for k, r in D.items() if k.startswith('sens_巻数 90')][0]
    w(f'- **巻数**: 滞空と経路長はほぼ巻数(エネルギー)に比例する。最大の 90 % まで巻くと {t90:.0f} s 程度だが、ゴム切れの危険が増える。')
    w('- **後流**: 主翼付け根に当たる旋回流が、トルクで左へ傾こうとする機体を右へ戻している。後流の扱いを変えると結果が'
      f'大きく変わる(旋回なし {sv("後流の旋回なし")["t"]:.0f} s、後流なし {sv("後流なし")["t"]:.0f} s)。この部分はモデルの不確かさが最も大きいので、推力線は試験で選ぶ前提にする。')
    w('')

    # 7
    w('## 7. モデルの前提と限界\n')
    w('- 翼素理論: 各翼素は 3 次元の揚力傾斜(揚力線理論)を使い、翼素どうしの誘導速度のやりとりは解かない。'
      'ロールの減衰・逆ヨーは近似。')
    w('- 失速: 最大揚力係数(主翼 1.15、尾翼 0.75)を超えると平板の特性へなめらかに移る簡易モデル。失速後の挙動の数値は目安。')
    w('- プロペラ: 推力軸方向の推力とトルクのみ(迎角のある流れで生じる横力・P ファクターは無視)。後流は運動量理論で、'
      '旋回成分は胴体での整流を見込んで 0.7 倍(感度表で 0 と 1.0 も確認)。')
    w('- ゴム: aero.py のトルク曲線(巻数の関数)。ゴム自身の慣性・ヒステリシス・結び目の偏りは無視。'
      f'事務用の輪ゴムの最大巻数・取り出しエネルギー(K = {P.RUBBER_K_TURNS}、{P.RUBBER_E_MAX:.0f} J/kg)は仮定なので、'
      '実物で切れるまで巻いた回数を数えて params.py を合わせる。')
    w(f'- ハブの当たり面(ボスの先端)の摩擦: トルクの {st["ac"].k_fric * 100:.0f} % を常に失うとした(μ {P.HUB_MU}、張力はトルクに比例)。'
      'ゴムが切れるとプロペラは止まり、止まった羽根の抗力(CD 0.55、羽根面積基準)を受ける。')
    w('- パチンコ: 線形ばね・質量なし。離脱後にゴムがプロペラに当たる可能性は計算していない(実機で確認)。')
    w('- 地面効果・突風・機体のたわみは無視。着地は重心高度 0 で判定。')
    w(f'\n計算時間 {time.time() - t_start:.0f} s({len(jobs)} 回の飛行)。')
    with open(os.path.join(OUT, 'sim_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
