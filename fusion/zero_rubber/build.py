# -*- coding: utf-8 -*-
"""
零戦型ゴム動力機 CAD ビルド

    python build.py                 # 全部: STL・質量特性・干渉確認・造形範囲確認・図
    python build.py --no-render     # 図を描かない(速い)
    python build.py --only wing_right,h_tail   # 指定部品だけ STL 出力
    python build.py --nose-variants 3,4,5      # 推力線(ダウン/ライト)を変えたノーズプラグを刷り分け用に出力
                                               # (3 は 3°/3°、4/5 のように書けばダウン 4°・ライト 5°)

出力
    stl/<部品>.stl                 推奨造形向き(床面 z=0)の STL。スライサーでサポートを付ける
    out/assembly.stl               組立状態(全部品 + 市販部品)
    out/exploded.stl               分解状態
    out/mass_properties.json       部品ごとの体積・質量・重心(aero.py が読む)
    out/checks.md                  干渉確認・ゴム通路の確認・造形範囲の確認
    out/parts_table.md             部品寸法表・推奨造形向き・市販部品表
    out/views_*.png                組立図(4 面)・分解図
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params as P          # noqa: E402
import geom                 # noqa: E402
import parts as PT          # noqa: E402

OUT = os.path.join(HERE, 'out')
STL = os.path.join(HERE, 'stl')

# ---------------------------------------------------------------------
#  分解図のずらし量 (dx, dy, dz)
# ---------------------------------------------------------------------
EXPLODE = {
    'spinner': (-70, 0, 0), 'propeller': (-50, 0, 0), 'nose_plug': (-28, 0, 0),
    'rubber_bar': (-60, 0, 0),
    'fuselage_front': (0, 0, 0), 'fuselage_rear': (40, 0, 0),
    'hatch': (40, 0, -30), 'motor_peg': (40, 0, -45),
    'wing_center': (0, 0, -40), 'wing_screw_1': (0, 0, -60), 'wing_screw_2': (0, 0, -60),
    'wing_right': (0, 35, -40), 'wing_left': (0, -35, -40),
    'wing_joiner_right': (0, 20, -40), 'wing_joiner_left': (0, -20, -40),
    'h_tail': (40, 0, 22), 'v_tail': (40, 0, 45), 'ht_pivot_pin': (40, 25, 10),
    'ht_screw': (40, 0, -30), 'ht_spring_tube': (40, 0, 8),
}

# ---------------------------------------------------------------------
#  推奨造形向き: 回転(組立座標 → 造形座標、z が造形方向)と説明
# ---------------------------------------------------------------------
def _R(*seq):
    M = np.eye(3)
    for ax, deg in seq:
        M = geom.rot_matrix(ax, deg) @ M
    return M


def _le_down(alpha_deg=0.0, left=False):
    """主翼・ジョイナー用: 翼弦方向(+X)を上、スパン方向を造形の X、翼面の法線を造形の Y に。
    alpha_deg だけ翼面内で回して、後退した前縁を床と平行にする。左は右の鏡像の姿勢"""
    G = PT.D['GAMMA']
    e_x, e_s = np.array([1.0, 0, 0]), np.array([0, math.cos(G), math.sin(G)])
    a = math.radians(alpha_deg)
    zp = math.cos(a) * e_x - math.sin(a) * e_s
    xp = math.sin(a) * e_x + math.cos(a) * e_s
    R = np.array([xp, np.cross(zp, xp), zp])
    if left:
        M = np.diag([1.0, -1.0, 1.0])
        R = M @ R @ M
    return R


def wing_le_slope_deg():
    """主翼の前縁(直線部)の後退角(翼面内)"""
    s1, s2 = PT.S0, P.WING_ETA_TIP * PT.S_TIP
    x1 = geom.wing_planform(s1 / PT.S_TIP, P)[0]
    x2 = geom.wing_planform(s2 / PT.S_TIP, P)[0]
    return math.degrees(math.atan2(x2 - x1, s2 - s1))


PRINT = {
    'fuselage_front': (_R(('y', -90)), '機首を下(分割面を上)に立てる。外皮は線 1 本の縦の壁'),
    'fuselage_rear': (_R(('y', 90)), '尾端を下(差込スリーブを上)に立てる。外皮は線 1 本の縦の壁'),
    'nose_plug': (_R(('y', 90)), 'カウル前面を上、差込部を下。ボスの後端(差込部の内側に浮く)にだけサポート'),
    'hatch': (_R(('y', 90)), '後端を下にして立てる(外皮・フランジとも縦の壁になる)'),
    'wing_center': (_R(('y', -90)), '前縁を下に立てる(翼弦が縦)。ジョイナーの角穴・ねじ穴は横向き'),
    'wing_right': (_le_down(wing_le_slope_deg()), '前縁を下に立てる(翼弦が縦、翼板は線 1 本の縦の壁)。前縁の直線部が床に沿うよう翼面内で回してある。ブリム 5 mm'),
    'wing_left': (_le_down(wing_le_slope_deg(), left=True), '同上(左右対称)'),
    'h_tail': (_R(('y', -P.HT_INCIDENCE_DEG), ('x', 180)), '上面を下にして平置き(平板なので床に密着。キール・補強リブが上に立つ)。積層 0.15 で翼板 3 層'),
    'v_tail': (_R(('x', 90)), '左側面(補強帯のない平らな面)を下にして平置き。積層 0.15 で板 3 層'),
    'propeller': (_R(('z', 90), ('y', 150)), 'プロペラ面を立てる(軸が水平)。1 枚を真下に向け、その翼端と上 2 枚の下側の縁にサポート'),
    'spinner': (_R(('y', 90)), '先端を上、スカートを下'),
    'rubber_bar': (PT.R_T.T, '平らな面を下に寝かせる(押出がバーの長さ方向に並び、曲げに強い)'),
    'motor_peg': (_R(('x', -90)), '頭を下にして立てる'),
    'wing_joiner_right': (_le_down(), '寝かせて刷る(押出が長さ方向に並び、曲げに強い)。2 本とも同じ形'),
    'wing_joiner_left': (_le_down(left=True), '同上'),
    'ht_pivot_pin': (_R(('x', 90)), '頭を下にして立てる'),
}
SUPPORT_LIFT = 0.0


SUPPORT_NOTE = {
    'nose_plug': 'ボスの後端と前面板の下(差込部の内側)。サポートが要る',
    'propeller': '羽根の下側の縁。サポートが要る',
    'wing_right': 'ジョイナーの角穴の天井(幅 3.3 のブリッジ)と楕円翼端の前縁。サポート不要〜翼端だけ',
    'wing_left': '同上',
    'wing_center': 'ジョイナーの角穴の天井(ブリッジ)',
    'fuselage_rear': '差込スリーブの付け根の内側の段(0.4 mm)',
    'h_tail': 'ピボット穴の天井(ブリッジ)',
}


def fdm_metrics(pm, line_w, lh=0.2):
    """造形向きのソリッドについて (細すぎて描けない面積の割合, 下向きの面積 >45°, うち >70°)"""
    import manifold3d as m3d
    bb = pm.bounding_box()
    tot = lost = 0.0
    for z in np.arange(bb[2] + lh / 2, bb[5], lh):
        cs = pm.slice(float(z))
        a = cs.area()
        if a <= 0:
            continue
        op = cs.offset(-line_w / 2, m3d.JoinType.Round).offset(line_w / 2, m3d.JoinType.Round)
        tot += a
        lost += max(a - op.area(), 0.0)
    v, t = geom.mesh_arrays(pm)
    a_, b_, c_ = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b_ - a_, c_ - a_)
    A = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(2 * A, 1e-12)
    zc = (a_[:, 2] + b_[:, 2] + c_[:, 2]) / 3
    up = zc > 0.3
    return lost / max(tot, 1e-9), float(A[(nz < -0.7072) & up].sum()), float(A[(nz < -0.94) & up].sum())


def print_pose(name, man):
    R, _ = PRINT[name]
    m = man.transform(geom.affine(R))
    lo = np.array(m.bounding_box()[:3])
    return m.translate((-lo).tolist())


# ---------------------------------------------------------------------
#  寸法表・市販部品表
# ---------------------------------------------------------------------
def part_specs():
    """部品ごとの役割・主要寸法・肉厚(params から)"""
    D = P.derived()
    return {
        'fuselage_front': ('前部胴体。ゴム室前半・キャノピー・主翼固定ねじボス 2 個・クリック受け穴・射出フック(機首下面)',
                           f'長さ {P.FUS_SPLIT_X:.0f}、最大幅 {2 * 13.6:.1f}、高さ(キャノピー込み) 34.5',
                           f'外皮 {P.FUS_T_FRONT}、ねじボス φ{P.SCREW_BOSS_D} x {P.SCREW_BOSS_H}(下穴 φ{P.SCREW_PILOT_D})'),
        'fuselage_rear': ('後部胴体。ゴム室後半・モーターペグ穴・ハッチ開口・尾翼ピボット耳・調整ねじ座ボス',
                          f'長さ {P.FUS_LEN - P.FUS_SPLIT_X:.0f} + 差込スリーブ {P.SLEEVE_LEN:.0f}',
                          f'外皮 {P.FUS_T_REAR}、スリーブ {P.SLEEVE_T}、ペグ穴 φ{P.MOTOR_PEG_D + 2 * P.FIT:.2f}(パッド φ{P.MOTOR_PEG_PAD_D})'),
        'nose_plug': ('カウル前面 + プロペラを受けるボス(ダウン {0}°・ライト {1}°、中をゴムが通る)+ おもり室。ゴムの出し入れ口のふた'.format(P.DOWN_THRUST_DEG, P.RIGHT_THRUST_DEG),
                      f'φ{2 * 12.0:.0f} x 差込 {P.PLUG_SPIGOT_LEN:.0f}、ボス φ{D["PLUG_BOSS_D"]:g} x 前へ {P.PLUG_BOSS_FRONT:g}',
                      f'前面 {P.PLUG_FACE_T}、差込部 {P.PLUG_SPIGOT_T}、ボス肉厚 {P.PLUG_BOSS_WALL}(ゴム穴 φ{P.RUBBER_BORE_D:g})'),
        'hatch': ('後部胴体下面のハッチ。内側フランジをモーターペグが貫通して留める',
                  f'{P.HATCH_X1 - P.HATCH_X0:.0f} x {2 * P.HATCH_HALF_W:.0f}', f'外皮 {P.FUS_T_REAR}、フランジ {P.HATCH_FLANGE_T}'),
        'wing_center': ('主翼中央部(接合部品)。左右のジョイナーの角穴、M2 ねじ 2 本で胴体へ',
                        f'翼幅 {2 * P.WING_ROOT_Y:.0f}、翼弦 {P.WING_ROOT_CHORD:.0f}',
                        f'翼板 {P.CENTER_T}、側壁 {P.CENTER_WALL_T}、キール {P.KEEL_W}、ねじ柱 φ{P.SCREW_PAD_D}、'
                        f'ジョイナー穴 {P.JOINER_W + 2 * P.PIN_FIT:.1f} 角 x 深さ {P.SPAR_SOCKET_LEN:g}'),
        'wing_right': ('右主翼(キャンバー薄板 + リブ + 一体の主桁)。付け根の角穴にジョイナーを差して wing_center へ',
                       f'翼幅 {150 - P.WING_ROOT_Y:.0f}(中心から 150)、付け根翼弦 {P.WING_ROOT_CHORD * (1 - (1 - P.WING_TAPER) * P.WING_ROOT_Y / 150 / P.WING_ETA_TIP):.1f}',
                       f'翼板 {P.WING_T}、リブ {P.RIB_T} x 深さ {P.RIB_DEPTH}(間隔 {P.RIB_PITCH:.0f})、付け根リブ {P.ROOT_RIB_T}、'
                       f'主桁 深さ {P.SPAR_H_ROOT}→{P.SPAR_H_TIP} x 幅 {P.SPAR_W_ROOT}→{P.SPAR_W_TIP}、'
                       f'ジョイナー穴 {P.JOINER_W + 2 * P.PIN_FIT:.1f} 角 x 深さ {P.JOINER_IN_WING:g}'),
        'wing_left': ('左主翼(右の鏡像)', '同上', '同上'),
        'h_tail': ('水平尾翼(平板 + 中央キール + 補強リブ)。ピボットピンと調整ねじで取付角を連続調整',
                   f'翼幅 {P.HT_SPAN:.0f}、中心翼弦 {P.HT_ROOT_CHORD:.0f}、取付角 {P.HT_INCIDENCE_DEG}°',
                   f'翼板 {P.HT_T}、キール {P.HT_KEEL_W} x {P.HT_KEEL_H}、補強 {P.HT_STIFF_W} x {P.HT_STIFF_DEPTH}、'
                   f'ピボット穴 φ{P.HT_PIVOT_D + 2 * P.PIN_FIT:.1f}'),
        'v_tail': ('垂直尾翼(平板)。差込舌を水平尾翼キールのスロットへ', f'高さ {P.VT_HEIGHT:.0f}、付け根翼弦 {P.VT_ROOT_X1 - P.VT_ROOT_X0:.0f}',
                   f'板厚 {P.VT_T}、付け根補強 {P.VT_ROOT_W} x {P.VT_ROOT_H}'),
        'propeller': (f'{P.PROP_BLADES} 枚プロペラ。ハブ後ろの穴をノーズのボスにかぶせて回す。ハブ前部の左右の溝にゴム掛けバーを落とし込む',
                      f'直径 {P.PROP_D:.0f}、ピッチ {P.PROP_PITCH:.0f}、最大翼弦 {P.PROP_CHORD_MAX:g}',
                      f'羽根 {P.PROP_T_ROOT}→{P.PROP_T_TIP}、ハブ φ{P.PROP_HUB_D:g} x {P.PROP_HUB_L:g}'
                      f'(穴 φ{D["PLUG_BOSS_D"] + 2 * P.PROP_JOURNAL_CLR:g} x 深さ {P.PROP_SOCKET_DEPTH:g}、'
                      f'バーの溝 幅 {P.PROP_BAR_W + 2 * P.PROP_BAR_CLR:.1f} x 深さ {P.PROP_BAR_H + 0.2:.1f})'),
        'spinner': ('スピナー。ハブ前部にはめてゴム掛けバーを前からふさぐ', f'φ{P.PROP_HUB_D:g} x {P.PROP_SPINNER_L:g}',
                    f'殻 {P.PROP_SPINNER_T}'),
        'rubber_bar': ('ゴム掛けバー。ゴムの輪をくぐらせてプロペラのハブ前部の溝に掛ける',
                       f'長さ {PT.bar_len():.1f}、断面 {P.PROP_BAR_W:g} x {P.PROP_BAR_H:g}(前後端は半円)', '中実'),
        'motor_peg': ('機尾のゴム掛けペグ。胴体の穴 → ハッチのフランジ → ゴムの輪 → 反対側 と通す。ハッチも留める',
                      f'φ{P.MOTOR_PEG_D:g}、頭 φ{P.MOTOR_PEG_HEAD[0]:g} x {P.MOTOR_PEG_HEAD[1]:g}', '中実、先端 0.4 面取り'),
        'wing_joiner_right': ('主翼ジョイナー(右)。主翼の桁の角穴と wing_center の角穴に差し、上反角と取付角を決める',
                              f'{P.JOINER_W:g} x {P.JOINER_H:g} x 長さ {P.SPAR_SOCKET_LEN + P.JOINER_IN_WING - 0.6:.1f}', '中実、両端 0.4 面取り'),
        'wing_joiner_left': ('主翼ジョイナー(左)。右と同じ形', '同上', '同上'),
        'ht_pivot_pin': ('水平尾翼のピボットピン。胴体上面の耳 → キール → 反対側の耳 と通す',
                         f'φ{P.HT_PIVOT_D:g}、頭 φ{P.HT_PIVOT_HEAD[0]:g} x {P.HT_PIVOT_HEAD[1]:g}', '中実、先端 0.3 面取り'),
    }


def bom():
    D = P.derived()
    import aero
    return [
        ('動力ゴム', f'事務用の輪ゴム 幅 {P.RUBBER_WIDTH:g} mm x 厚み 約 {P.RUBBER_THICK:g} mm',
         f'ひばり結びでつないで 1 本の輪にし、長さ {P.RUBBER_LOOP_LEN:.0f} mm(2 本どり)', '1 本 + 予備'),
        ('ハブの潤滑', 'シリコングリス(なければシリコーンオイル)', 'ボスの外周と先端に薄く塗る', '少量'),
        ('主翼固定ねじ', f'M2 x {P.WING_SCREW_LEN:.0f} ナイロンなべ小ねじ', 'キール下から胴体内のボスへ', '2'),
        ('尾翼調整ねじ', f'M2 x {P.HT_SCREW_LEN:.0f} ナイロンなべ小ねじ', '胴体下面の座ボスから水平尾翼キールへ', '1'),
        ('尾翼ばね', 'シリコンチューブ 内径 2 x 外径 3 mm', '長さ 3 mm に切る(組むと約 2.5 mm に縮む)', '1'),
        ('おもり', 'タングステンパテ or 鉛板', 'ノーズプラグのおもり室。量は aero_report.md', '約 1〜2 g'),
        ('トリムタブ', 'アルミ箔テープ or 0.1 mm アルミ板', '方向舵後縁に貼って曲げる(旋回調整)', '1'),
        ('接着剤', '瞬間接着剤(CA)', '垂直尾翼の固定。ジョイナーがゆるいときも', '少量'),
        ('M2 タップ(任意)', 'M2 x 0.4', '下穴 φ1.6 をねじ立て(ナイロンねじならセルフタップでも可)', '1'),
        ('ドリル刃・やすり', 'φ1.6 / φ2.3 / φ3.3、細い平やすり', '造形後の穴さらい(ねじ下穴・ピボット穴・ペグ穴、ジョイナーの角穴)', '各 1'),
        ('ゴム巻き器', '10:1 程度のワインダー', '引き伸ばし巻き用', '1'),
        ('ゴム式パチンコ', '輪ゴム or 模型用ゴム 1 本を棒の先に輪で掛ける', '射出速度の目安は aero_report.md', '1'),
    ]


def write_tables(mp):
    L = ['# 部品寸法表・市販部品表(build.py が自動生成)\n',
         f'PLA 密度 {P.MAT_DENSITY} g/cm³・中実で計算。寸法は mm。STL は stl/ に推奨造形向きで出力。\n',
         '## 造形部品\n',
         '| 部品 | 役割 | 主要寸法 | 肉厚・穴 | 質量 g | 外形(組立) X x Y x Z |',
         '|---|---|---|---|---|---|']
    specs = part_specs()
    for k, d in mp['parts'].items():
        bb = np.array(d['bbox'])
        sz = bb[3:] - bb[:3]
        role, dims, th = specs[k]
        L.append(f'| {k} | {role} | {dims} | {th} | {d["mass_g"]:.2f} | {sz[0]:.1f} x {sz[1]:.1f} x {sz[2]:.1f} |')
    L.append(f'| **合計** | | | | **{sum(d["mass_g"] for d in mp["parts"].values()):.2f}** | |')
    L.append('')
    L.append('## 推奨造形向き・サポート\n')
    L.append('| 部品 | 向きとサポート |\n|---|---|')
    for k in mp['parts']:
        L.append(f'| {k} | {PRINT[k][1]} |')
    L.append('')
    L.append('## 市販部品・異素材\n')
    L.append('| 品名 | 仕様 | 寸法・使い方 | 数量 |\n|---|---|---|---|')
    for row in bom():
        L.append('| ' + ' | '.join(row) + ' |')
    L.append('')
    with open(os.path.join(OUT, 'parts_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))


# ---------------------------------------------------------------------
#  チェック
# ---------------------------------------------------------------------
def interference(parts, hw):
    """全ペアの交差体積。市販品はその受け穴と、印刷部品同士は接触面だけを想定(体積 ~0)"""
    items = list(parts.items()) + list(hw.items())
    boxes = {k: np.array(v.bounding_box()) for k, v in items}
    rows = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, ma = items[i]
            b, mb = items[j]
            ba, bb = boxes[a], boxes[b]
            if np.any(ba[:3] > bb[3:]) or np.any(bb[:3] > ba[3:]):
                continue
            v = (ma ^ mb).volume()
            if v > 0.01:
                rows.append((a, b, v))
    return rows


def insertion_path(parts):
    """差し込む部品を抜く向きへ少しずつずらし、途中で受け側と干渉しないか(アンダーカットがないか)。
    クリック突起(片側 ~0.04 mm³)の乗り上げは想定内なので、許容 0.2 mm³"""
    rows = []
    for a, b, axis, L in (('nose_plug', 'fuselage_front', -1.0, P.PLUG_SPIGOT_LEN),
                          ('fuselage_rear', 'fuselage_front', 1.0, P.SLEEVE_LEN)):
        worst = max(((parts[a].translate([axis * d, 0, 0]) ^ parts[b]).volume(), d)
                    for d in np.linspace(0.25, L, 12))
        rows.append((a, b, L, worst[0], worst[1]))
    return rows


def motor_clearance(parts, hw):
    env = PT.motor_envelope()
    rows = []
    for k, v in list(parts.items()) + list(hw.items()):
        if k == 'motor_peg':
            continue
        iv = (env ^ v).volume()
        if iv > 0.01:
            rows.append((k, iv))
    return rows


def min_gaps(parts, hw):
    """動く部品・はめあいの最小すきま(manifold の min_gap、探索範囲 3 mm)"""
    pairs = [('propeller', 'nose_plug'), ('propeller', 'fuselage_front'), ('spinner', 'propeller'), ('spinner', 'rubber_bar'),
             ('rubber_bar', 'propeller'), ('motor_peg', 'fuselage_rear'), ('motor_peg', 'hatch'),
             ('h_tail', 'fuselage_rear'), ('h_tail', 'v_tail'), ('wing_center', 'fuselage_front'),
             ('wing_right', 'wing_center'), ('wing_right', 'fuselage_front'), ('hatch', 'fuselage_rear'),
             ('nose_plug', 'fuselage_front'), ('fuselage_rear', 'fuselage_front'),
             ('wing_joiner_right', 'wing_right'), ('wing_joiner_right', 'wing_center'),
             ('ht_pivot_pin', 'fuselage_rear'), ('ht_pivot_pin', 'h_tail')]
    allp = dict(parts)
    allp.update(hw)
    return [(a, b, allp[a].min_gap(allp[b], 3.0)) for a, b in pairs]


# ---------------------------------------------------------------------
#  図
# ---------------------------------------------------------------------
COLORS = {
    'fuselage_front': '#c9c3a6', 'fuselage_rear': '#c9c3a6', 'hatch': '#b5ae8d', 'nose_plug': '#3b3b3b',
    'wing_center': '#bfb999', 'wing_right': '#d6d0b4', 'wing_left': '#d6d0b4',
    'h_tail': '#d6d0b4', 'v_tail': '#d6d0b4', 'propeller': '#6b4f2a', 'spinner': '#6b4f2a',
}
HW_COLOR = '#2f5d8a'


def render(scene, path, views, title, size=900, ncols=2):
    """scene: [(名前, Manifold)]、views: [(elev, azim, 見出し)]。Z バッファで描いて並べる"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import raster
    meshes = []
    for i, (name, man) in enumerate(scene):
        v, t = geom.mesh_arrays(man)
        meshes.append((v[t], np.array(matplotlib.colors.to_rgb(COLORS.get(name, HW_COLOR))), i))
    n_v = len(views)
    cols = min(ncols, n_v)
    rows = math.ceil(n_v / cols)
    w_in = 6.4 if cols > 1 else 11.0
    fig = plt.figure(figsize=(w_in * cols, w_in * rows + 0.6))
    for k, (elev, azim, sub) in enumerate(views):
        img = raster.render_view(meshes, elev, azim, size=size)
        ax = fig.add_subplot(rows, cols, k + 1)
        ax.imshow(img, interpolation='lanczos')
        ax.set_axis_off()
        if sub:
            ax.set_title(sub, fontsize=12)
    fig.suptitle(title, fontsize=15)
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.02, hspace=0.06)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def render_grid(items, path, title, size=520):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import raster
    cols = 4
    rows = math.ceil(len(items) / cols)
    fig = plt.figure(figsize=(4.2 * cols, 4.4 * rows + 0.6))
    for k, (name, man) in enumerate(items):
        v, t = geom.mesh_arrays(man)
        bb = np.array(man.bounding_box())
        dims = bb[3:] - bb[:3]
        # 造形面(z=0)を薄い板で表す
        plate = geom.box(bb[0] - 3, bb[3] + 3, bb[1] - 3, bb[4] + 3, -0.6, 0.0)
        pv, pt = geom.mesh_arrays(plate)
        meshes = [(v[t], np.array(matplotlib.colors.to_rgb(COLORS.get(name, HW_COLOR))), 0),
                  (pv[pt], np.array([0.55, 0.6, 0.68]), 1)]
        img = raster.render_view(meshes, 18, -60, size=size)
        ax = fig.add_subplot(rows, cols, k + 1)
        ax.imshow(img, interpolation='lanczos')
        ax.set_axis_off()
        ax.set_title(f'{name}\n{dims[0]:.0f} x {dims[1]:.0f} x 高さ {dims[2]:.0f} mm', fontsize=10)
    fig.suptitle(title, fontsize=14)
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.03, hspace=0.18)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def jp_font():
    import matplotlib
    from matplotlib import font_manager
    for f in ('Yu Gothic', 'Meiryo', 'MS Gothic', 'Noto Sans CJK JP', 'IPAexGothic'):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            matplotlib.rcParams['font.family'] = f
            return


# ---------------------------------------------------------------------
def nose_variants(spec):
    """推力線の角度を変えたノーズプラグを stl/nose_plug_d<ダウン>_r<ライト>.stl に出力し、すきまを確認する。
    プロペラ・スピナーは軸まわりに回転対称なので、どの角度のノーズプラグにもそのまま使える"""
    import importlib
    global PT
    base = (P.DOWN_THRUST_DEG, P.RIGHT_THRUST_DEG)
    front = PT.fuselage_parts()[0]
    rows = []
    try:
        for tok in spec.split(','):
            d, r = (float(v) for v in tok.split('/')) if '/' in tok else (float(tok),) * 2
            P.DOWN_THRUST_DEG, P.RIGHT_THRUST_DEG = d, r
            PT = importlib.reload(PT)
            plug, prop = PT.nose_plug(), PT.propeller()
            # 羽根・ハブとカウル前面のすきま(ハブがかぶさるボスの突き出し部分を除いて測る)
            s0 = P.PLUG_FACE_T + 0.01
            boss = geom.cyl_between(PT.axis_pt(s0), PT.axis_pt(P.derived()['BOSS_FRONT_S'] + 1),
                                    P.derived()['PLUG_BOSS_D'] / 2 + 0.6, 48)
            g_face = prop.min_gap(plug - boss, 5.0)
            g_fus = prop.min_gap(front, 5.0)
            v_fus = (plug ^ front).volume()
            name = f'nose_plug_d{d:g}_r{r:g}'
            geom.write_stl(os.path.join(STL, f'{name}.stl'), print_pose('nose_plug', plug))
            rows.append((name, d, r, plug.volume() / 1000 * P.MAT_DENSITY, g_face, g_fus, v_fus))
    finally:
        P.DOWN_THRUST_DEG, P.RIGHT_THRUST_DEG = base
        PT = importlib.reload(PT)
    print('| ファイル | ダウン | ライト | 質量 g | 羽根・ハブ↔カウル前面 mm | プロペラ↔前部胴体 mm | ノーズ∩前部胴体 mm³ |')
    print('|---|---|---|---|---|---|---|')
    for n, d, r, m, g1, g2, v in rows:
        print(f'| stl/{n}.stl | {d:g}° | {r:g}° | {m:.2f} | {g1:.2f} | {g2:.2f} | {v:.3f} |')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--nose-variants', default='', help='例: 3,4,5 または 3/4,5/5(ダウン/ライト °)')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(STL, exist_ok=True)
    if a.nose_variants:
        nose_variants(a.nose_variants)
        return
    t0 = time.time()
    parts, hw = PT.build_all()
    print(f'build {time.time() - t0:.1f} s')
    only = [s for s in a.only.split(',') if s]

    # ---- 質量特性 ----
    mp = {'units': 'mm, g', 'density': P.MAT_DENSITY, 'parts': {}}
    for k, m in parts.items():
        d = geom.mass_props(m, P.MAT_DENSITY)
        d['surface_mm2'] = m.surface_area()
        d['triangles'] = m.num_tri()
        d['bbox'] = list(m.bounding_box())
        mp['parts'][k] = d
    mp['fuselage_wetted_mm2'] = PT.fus_outer().surface_area()
    mp['launch_hook_seat'] = PT.launch_hook_seat()
    with open(os.path.join(OUT, 'mass_properties.json'), 'w', encoding='utf-8') as f:
        json.dump(mp, f, indent=1, ensure_ascii=False)
    write_tables(mp)
    print('部品               質量 g   重心 x     y      z')
    tot = 0
    for k, d in mp['parts'].items():
        tot += d['mass_g']
        print(f'{k:18s} {d["mass_g"]:6.2f} {d["cg"][0]:7.1f} {d["cg"][1]:6.1f} {d["cg"][2]:6.1f}')
    print(f'{"印刷部品 合計":16s} {tot:6.2f}')

    # ---- STL ----
    for k, m in parts.items():
        if only and k not in only:
            continue
        geom.write_stl(os.path.join(STL, f'{k}.stl'), print_pose(k, m))
    if not only:
        allm = list(parts.values()) + list(hw.values())
        geom.write_stl(os.path.join(OUT, 'assembly.stl'), allm)
        ex = [m.translate(list(EXPLODE.get(k, (0, 0, 0)))) for k, m in list(parts.items()) + list(hw.items())]
        geom.write_stl(os.path.join(OUT, 'exploded.stl'), ex)
    print(f'stl {time.time() - t0:.1f} s')

    # ---- 確認 ----
    L = ['# CAD 確認結果(build.py が自動生成)\n']
    inter = interference(parts, hw)
    L.append('## 1. 干渉(交差体積 > 0.01 mm³ の組)\n')
    if inter:
        L.append('| 部品 A | 部品 B | 交差体積 mm³ |\n|---|---|---|')
        L += [f'| {a} | {b} | {v:.3f} |' for a, b, v in inter]
    else:
        L.append('干渉なし(全 {} 部品・市販品の全組み合わせ)'.format(len(parts) + len(hw)))
    L.append('')
    mc = motor_clearance(parts, hw)
    L.append(f'## 2. ゴム通路(ノーズのボス後端 x={P.PLUG_BOSS_BACK:.0f} → ペグ x={P.MOTOR_PEG_X:.0f}、半径 {P.MOTOR_ENVELOPE_R} mm の円柱。'
             f'ペグの手前 {P.MOTOR_ENVELOPE_TAPER:.0f} mm はゴムの輪だけなので半径 {P.MOTOR_ENVELOPE_R_END} mm まで絞る)\n')
    L.append('ゴム通路に入り込む部品: ' + (', '.join(f'{k} ({v:.2f} mm³)' for k, v in mc) if mc else 'なし'))
    L.append('')
    L.append('## 3. すきま(はめあい・回転部)\n')
    L.append('| 部品 A | 部品 B | 最小すきま mm |\n|---|---|---|')
    for a_, b_, g in min_gaps(parts, hw):
        L.append(f'| {a_} | {b_} | {g:.3f} |')
    L.append('')
    L.append('## 3b. 差し込み経路(抜く向きへ 0.25 mm〜差込長さまでずらした途中の最大交差体積。許容 0.2 mm³ = クリック突起)\n')
    L.append('| 差す部品 | 受け側 | 差込長さ mm | 最大交差体積 mm³ | そのときの抜き量 mm | 判定 |\n|---|---|---|---|---|---|')
    for a_, b_, ln, v, d in insertion_path(parts):
        L.append(f'| {a_} | {b_} | {ln:.1f} | {v:.3f} | {d:.2f} | {"OK" if v < 0.2 else "**入らない**"} |')
    L.append('')
    L.append(f'## 4. 造形範囲(想定 {P.PRINTER_XYZ[0]} x {P.PRINTER_XYZ[1]} x {P.PRINTER_XYZ[2]} mm、'
             f'Z はサポート {SUPPORT_LIFT} mm 込み)\n')
    L.append('| 部品 | 造形時の寸法 X x Y x Z mm | 判定 | 向き |\n|---|---|---|---|')
    for k, m in parts.items():
        pm = print_pose(k, m)
        bb = np.array(pm.bounding_box())
        dims = bb[3:] - bb[:3]
        dims_l = dims + np.array([0, 0, SUPPORT_LIFT])
        fit = all(dims_l[i] <= P.PRINTER_XYZ[i] for i in range(3)) or \
            (dims_l[1] <= P.PRINTER_XYZ[0] and dims_l[0] <= P.PRINTER_XYZ[1] and dims_l[2] <= P.PRINTER_XYZ[2])
        L.append(f'| {k} | {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} | {"OK" if fit else "**はみ出し**"} | {PRINT[k][1]} |')
    L.append('')
    L.append(f'## 5. FDM の造形性(ノズル 0.4、推奨造形向き)\n')
    L.append(f'- 細すぎる壁: 各層(0.2 mm ごと)の断面から、幅 {P.FDM_LINE - 0.05:.2f} mm の線で描けない部分の面積の割合')
    L.append('- 下向きの面: 鉛直から 45° より寝ている下向きの面(床の上 0.3 mm より上)。穴の天井(ブリッジ)も含む\n')
    L.append('| 部品 | 描けない割合 | 下向きの面 mm²(うち 70° 超) | 主な場所 |\n|---|---|---|---|')
    for k, m in parts.items():
        pm = print_pose(k, m)
        lost, ov, ov70 = fdm_metrics(pm, P.FDM_LINE - 0.05)
        L.append(f'| {k} | {100 * lost:.1f} % | {ov:.0f}({ov70:.0f}) | {SUPPORT_NOTE.get(k, "")} |')
    L.append('')
    txt = '\n'.join(L)
    with open(os.path.join(OUT, 'checks.md'), 'w', encoding='utf-8') as f:
        f.write(txt)
    print(txt)
    print(f'checks {time.time() - t0:.1f} s')

    # ---- 図 ----
    if not a.no_render:
        jp_font()
        scene = list(parts.items()) + list(hw.items())
        render(scene, os.path.join(OUT, 'views_assembly.png'),
               [(25, -125, '斜め上'), (0, -90, '側面(右)'), (90, -90, '上面'), (0, 180, '正面')],
               '零戦型ゴム動力機 組立図')
        ex = [(k, m.translate(list(EXPLODE.get(k, (0, 0, 0))))) for k, m in scene]
        render(ex, os.path.join(OUT, 'views_exploded.png'), [(22, -120, '')], '零戦型ゴム動力機 分解図', size=1300, ncols=1)
        # 造形向き(床面 = 下、z が造形方向)。斜め横から
        pp = [(k, print_pose(k, m)) for k, m in parts.items() if k != 'wing_left']
        render_grid(pp, os.path.join(OUT, 'views_print.png'), '推奨造形向き(下が造形面。この向きでスライサーへ)')
        print(f'render {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
