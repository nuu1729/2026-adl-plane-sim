# -*- coding: utf-8 -*-
"""ブラウザ版エンジン(glider_engine.js)が Python 版と同じ結果を出すか確かめる(Node.js が必要)

    python test_web_engine.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
import glider_model as gm  # noqa: E402
import flight_sim as fs  # noqa: E402

CASES = [
    ('既定(30 cm・10°)', {}),
    ('20 cm・30°', {'PULL': 200.0, 'LAUNCH_ANGLE_DEG': 30.0}),
    ('初版の軽い機体(失速・テールスライドあり)', {'WING_T': 0.45, 'WING_CAMBER': 0.04, 'STATIC_MARGIN': 0.10,
                                     'HT_INCIDENCE_DEG': 1.4, 'HT_Z': -2.6}),
    ('おもり固定・スパン 220', {'WING_SPAN': 220.0, 'BALLAST_MASS': 4.0}),
]
KEYS = [('mass_g', 0.01), ('v_release', 0.01), ('theta_release', 0.02), ('flight_time', 0.02),
        ('distance', 0.02), ('max_height', 0.02)]

JS = r"""
const E = require(process.argv[1]);
const cases = JSON.parse(process.argv[2]);
const out = cases.map((p) => { const g = new E.Glider(p); const t = g.trim(); const s = E.simulate(g).summary;
  return { s, np: g.npX, ballast: g.ballast, trimCL: t ? t.CL : null }; });
console.log(JSON.stringify(out));
"""


def main():
    js = subprocess.run(['node', '-e', JS, os.path.join(ROOT, 'glider_engine.js'), json.dumps([c for _, c in CASES])],
                        capture_output=True, text=True, check=True)
    res = json.loads(js.stdout)
    ok_all = True
    for (name, over), r in zip(CASES, res):
        P = gm.load_params()
        for k, v in over.items():
            setattr(P, k, v)
        g = gm.Glider(P)
        tr = g.trim()
        s = fs.simulate(g)['summary']
        print('■ ' + name)
        pairs = [('中立点 x [mm]', g.np_x * 1e3, r['np'] * 1e3, 0.002), ('おもり [g]', g.ballast_g, r['ballast'], 0.01),
                 ('トリム CL', tr['CL'] if tr else 0, r['trimCL'] or 0, 0.01)]
        pairs += [(k, s[k], r['s'][k], tol) for k, tol in KEYS]
        for label, py, jsv, tol in pairs:
            ok = abs(py - jsv) <= tol * max(1.0, abs(py))
            ok_all &= ok
            print('  %-4s %-16s python %9.4f   js %9.4f' % ('OK' if ok else 'NG', label, py, jsv))
    print('\n' + ('すべて一致' if ok_all else '不一致あり'))
    return ok_all


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
