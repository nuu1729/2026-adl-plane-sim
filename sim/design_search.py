# -*- coding: utf-8 -*-
"""
発射条件(glider_params の PULL / LAUNCH_ANGLE_DEG)のまま、滑空へきれいに移る設計を探す

    python design_search.py                 # 既定の探索範囲
    python design_search.py --quick         # 粗く

各候補について 尾翼取付角をトリム CL 目標に合わせ → おもりを静安定余裕から決め → 飛ばす。
評価: 離脱後に失速しない(最大迎角 < 12°)ことを条件に、飛行時間が長い順。
"""
import argparse
import itertools
import math
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glider_model as gmod  # noqa: E402
import flight_sim as fs  # noqa: E402


def evaluate(args):
    over = dict(args)
    target = over.pop('TRIM_CL')
    P = gmod.load_params()
    for k, v in over.items():
        setattr(P, k, v)
    it = fs.tune_tail(P, target, iters=10)
    P.HT_INCIDENCE_DEG = round(it, 2)
    gl = gmod.Glider(P)
    tr = gl.trim()
    s = fs.simulate(gl)['summary']
    return dict(args, HT_INCIDENCE_DEG=P.HT_INCIDENCE_DEG, ballast=gl.ballast_g, cap=gl.ballast_capacity_g,
                mass=gl.mass * 1e3, V_trim=tr['V'] if tr else float('nan'), LD=tr['LD'] if tr else float('nan'),
                **{k: s.get(k) for k in ('flight_time', 'distance', 'max_height', 'v_release', 'theta_release',
                                         'alpha_max', 'v_min', 'gamma_max', 'sink_end')})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--span', action='store_true', help='主翼スパンとトリム CL を振る')
    ap.add_argument('--margin', action='store_true', help='静安定余裕を広く振る')
    a = ap.parse_args()
    if a.margin:
        grid = dict(WING_CAMBER=[0.03], TRIM_CL=[0.2, 0.25, 0.28],
                    STATIC_MARGIN=[0.0, 0.02, 0.04, 0.06])
    elif a.span:
        grid = dict(WING_SPAN=[190.0, 220.0, 260.0], WING_CAMBER=[0.03, 0.04],
                    TRIM_CL=[0.3, 0.35, 0.4, 0.45], STATIC_MARGIN=[0.10])
    else:
      grid = dict(
        WING_CAMBER=[0.02, 0.03, 0.04],
        TRIM_CL=[0.2, 0.25, 0.3, 0.4] if not a.quick else [0.25, 0.4],
        STATIC_MARGIN=[0.10, 0.18],
      )
    keys = list(grid)
    cases = [list(zip(keys, v)) for v in itertools.product(*grid.values())]
    with Pool(min(6, os.cpu_count() or 2)) as pool:
        rows = pool.map(evaluate, cases)
    ok = lambda r: (r['alpha_max'] or 99) < 12
    for r in rows:
        if 'WING_SPAN' not in r:
            r['WING_SPAN'] = gmod.load_params().WING_SPAN
    rows.sort(key=lambda r: (not ok(r), -r['flight_time']))
    hdr = '%-5s %-6s %-5s %-5s | %6s %5s %5s %5s | %5s %5s %6s %5s %5s %5s %5s' % (
        'span', 'camb', 'CL', 'SM', 'it[°]', 'おもり', '質量', 'Vtr', '時間', '距離', '最高', 'αmax', 'Vmin', 'γmax', '沈下')
    lines = [hdr]
    for r in rows:
        lines.append('%-5.0f %-6.2f %-5.2f %-5.2f | %6.2f %5.1f %5.1f %5.1f | %5.1f %5.1f %6.1f %5.1f %5.1f %5.0f %5.2f %s' % (
            r.get('WING_SPAN', 260), r['WING_CAMBER'], r['TRIM_CL'], r['STATIC_MARGIN'], r['HT_INCIDENCE_DEG'], r['ballast'], r['mass'],
            r['V_trim'], r['flight_time'], r['distance'], r['max_height'], r['alpha_max'] or 0, r['v_min'] or 0,
            r['gamma_max'] or 0, r['sink_end'] or 0, '' if ok(r) else '失速'))
    text = '\n'.join(lines)
    print(text)
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    with open(os.path.join(HERE, 'out', 'design_search%s.txt' % ('_span' if a.span else '_margin' if a.margin else '')), 'w', encoding='utf-8') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
