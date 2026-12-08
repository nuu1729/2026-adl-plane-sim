# -*- coding: utf-8 -*-
"""
ゴム発射式 3D プリント・グライダー(body / wing / h_tail の 3 パーツ)生成スクリプト
Autodesk Fusion Python API 用(Design ワークスペースで実行)

    寸法はすべて glider_params.py、形の定義は glider_geom.py にある(シミュレーションと共通)。
    このファイルは Fusion の B-Rep を組み立てるだけ。

できるもの
    rg_body / rg_wing / rg_h_tail : 組立状態に配置した 3 部品(それぞれ別コンポーネント)
    rg_print_layout               : 同じ 3 部品を印刷向きに並べたもの(非表示)
    新しいデザイン 3 つ(未保存)      : 部品ごとに 1 つずつ、印刷向きで(PART_DOCS)
    EXPORT_DIR に
        body.step / wing.step / h_tail.step                … 部品ごとの STEP、印刷向き(EXPORT_STEP)
        body.stl / wing.stl / h_tail.stl                   … 印刷向き(そのままスライサーへ)
        body_assembled.stl ほか                            … 組立状態(確認・CFD 用)
        mass_properties.json                                … 実形状の質量・重心(sim/flight_sim.py --mass で使う)

部品と組み立て
    body   : 側面形の板(厚み BODY_T)。垂直尾翼・ゴムフック・機首おもり穴・主翼台座・尾翼スロット一体。
             横に寝かせて印刷(サポート不要)
    wing   : 円弧キャンバーの薄板 + 上反角 + リブ。中央サドルの溝を胴体の台座に上からかぶせ、
             サドル内の横桟が台座の切欠きに入って前後位置が決まる。
             後縁を下に立てて印刷(サポート不要、ブリム推奨)
    h_tail : 平板。胴体のスロットへ横から差し込み、中央で接着。取付角はスロットの角度で決まる。
             平置き印刷
"""

import adsk.core
import adsk.fusion
import importlib
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import glider_params as P  # noqa: E402
import glider_geom as GG  # noqa: E402

COMPONENT_PREFIX = 'rg_'
EXPORT_STL = True
EXPORT_STEP = True      # 部品ごとの STEP(印刷向き)を EXPORT_DIR に出す
PART_DOCS = True        # 部品ごとに新しいデザインを開く(未保存。必要なら各自で保存・エクスポート)
EXPORT_DIR = os.path.join(os.path.expanduser('~'), 'Desktop', 'rubber_glider_out')

MM = 0.1            # mm → cm(Fusion API の内部単位)
EPS = 0.05          # 面接触を避けるための重なり
BIG = 1000.0        # 半空間カット用の大きな箱


# =====================================================================
#  パラメータチェック
# =====================================================================
def check_params(geo):
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    for name in ('BODY_T', 'SADDLE_WALL', 'TRUSS_FLANGE', 'TRUSS_WEB', 'WING_RIB_T'):
        v = getattr(P, name)
        need(v >= P.MIN_WALL, '%s=%.2f が最小肉厚 %.2f 未満' % (name, v, P.MIN_WALL))
    need(P.WING_T >= 0.4, 'WING_T は 0.4 mm 以上にしてください(ノズル 1 本分)')
    need(P.HT_T >= 0.3 and P.FIN_T >= 0.3, 'HT_T / FIN_T は 0.3 mm 以上にしてください')
    need(P.NOSE_R - P.BALLAST_D / 2 >= P.MIN_WALL * 2, 'おもり穴の周りの肉が足りません(NOSE_R を大きく)')
    need(P.NOSE_R * 2 >= P.BOOM_H_FRONT, '機首の円盤がブームより小さい')
    need(P.HOOK_NOTCH_Z + P.HOOK_NOTCH_DEPTH < P.HOOK_DROP, 'フックの V 溝が先端からはみ出します')
    need(P.HOOK_LEN - P.HOOK_NOTCH_DEPTH - P.HOOK_CHAMFER >= P.MIN_WALL, 'フックが細すぎます')
    need(P.HOOK_X - P.HOOK_LEN / 2 >= P.NOSE_CX - P.NOSE_R, 'フックが機首より前にあります')
    te = geo.wing_to_asm(P.WING_CHORD, 0, 0)
    need(te[2] >= 0.3, '主翼台座の後端が胴体上辺より下になります(WING_Z を上げるか取付角を小さく)')
    need(te[2] - P.SADDLE_DEPTH <= -1.0, 'SADDLE_DEPTH が浅く、サドルが胴体を挟めません')
    zc = geo.wing_to_asm(P.CROSSBAR_POS * P.WING_CHORD, 0, 0)[2]
    need(zc - P.CROSSBAR_H - P.FIT_CLEARANCE / 2 > -P.TRUSS_FLANGE, '横桟の切欠きが深すぎます')
    need(P.CROSSBAR_POS * P.WING_CHORD - P.CROSSBAR_LEN / 2 >= 3 and
         P.CROSSBAR_POS * P.WING_CHORD + P.CROSSBAR_LEN / 2 <= P.WING_CHORD - 3, '横桟が翼弦からはみ出します')
    if geo.CAMBER_H > 0:
        need(geo.CAMBER_H - P.WING_T / 2 > 0.3, 'キャンバーが板厚に比べて小さすぎます(リブが作れない)')
    need(P.WING_TIP_R <= P.WING_CHORD * 0.8, 'WING_TIP_R が大きすぎます')
    need(P.HT_TIP_R <= P.HT_CHORD * 0.8, 'HT_TIP_R が大きすぎます')
    # 尾翼スロットがブームの中に収まるか
    ht = (P.HT_T + P.FIT_CLEARANCE) / 2
    for x in (0.0, P.HT_CHORD):
        p = geo.tail_to_asm(x, 0, 0)
        need(p[2] + ht <= -P.MIN_WALL and p[2] - ht >= geo.boom_bottom(p[0]) + P.MIN_WALL,
             '尾翼スロットがブームからはみ出します(HT_Z / BOOM_H_REAR を見直す)')
    need(geo.HT_LE_X > te[0] + 5, '水平尾翼が主翼に近すぎます')
    return errs


# =====================================================================
#  形状ユーティリティ(TemporaryBRepManager の一時ボディ、mm 単位で扱う)
# =====================================================================
def _pt(p):
    return adsk.core.Point3D.create(p[0] * MM, p[1] * MM, p[2] * MM)


def _vec(v):
    return adsk.core.Vector3D.create(v[0], v[1], v[2])


class Geo:
    def __init__(self):
        self.t = adsk.fusion.TemporaryBRepManager.get()

    def box(self, x0, x1, y0, y1, z0, z1):
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        z0, z1 = min(z0, z1), max(z0, z1)
        return self.obox(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                         (1, 0, 0), (0, 1, 0), x1 - x0, y1 - y0, z1 - z0)

    def obox(self, center, ldir, wdir, length, width, height):
        """任意向きの直方体(高さ方向 = ldir × wdir)"""
        obb = adsk.core.OrientedBoundingBox3D.create(
            _pt(center), _vec(ldir), _vec(wdir), length * MM, width * MM, height * MM)
        return self.t.createBox(obb)

    def cyl(self, p1, p2, r):
        return self.t.createCylinderOrCone(_pt(p1), r * MM, _pt(p2), r * MM)

    def prism_xz(self, poly, y0, y1):
        """XZ 面の凸多角形を Y 方向 [y0, y1] に押し出す(外接箱から各辺の外側を切り落とす)"""
        pts = GG.poly_ccw(poly)
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        body = self.box(min(xs) - 1, max(xs) + 1, y0, y1, min(zs) - 1, max(zs) + 1)
        for i in range(len(pts)):
            (ax, az), (bx, bz) = pts[i], pts[(i + 1) % len(pts)]
            L = math.hypot(bx - ax, bz - az)
            if L < 1e-6:
                continue
            dx, dz = (bx - ax) / L, (bz - az) / L
            rx, rz = dz, -dx                                       # 右側(= 外側)
            c = ((ax + bx) / 2 + rx * BIG / 2, (y0 + y1) / 2, (az + bz) / 2 + rz * BIG / 2)
            self.cut(body, self.obox(c, (dx, 0, dz), (0, 1, 0), BIG, (y1 - y0) + 4, BIG))
        return body

    def shape(self, shape, y0, y1):
        if shape[0] == 'circle':
            _, cx, cz, r = shape
            return self.cyl((cx, y0, cz), (cx, y1, cz), r)
        return self.prism_xz(shape[1], y0, y1)

    def _bool(self, target, tool, kind):
        if not self.t.booleanOperation(target, tool, kind):
            raise RuntimeError('ブーリアン演算に失敗しました')
        return target

    def union(self, a, b):
        return self._bool(a, b, adsk.fusion.BooleanTypes.UnionBooleanType)

    def cut(self, a, b):
        return self._bool(a, b, adsk.fusion.BooleanTypes.DifferenceBooleanType)

    def intersect(self, a, b):
        return self._bool(a, b, adsk.fusion.BooleanTypes.IntersectionBooleanType)

    def union_all(self, bodies):
        r = bodies[0]
        for b in bodies[1:]:
            self.union(r, b)
        return r

    def copy(self, body):
        return self.t.copy(body)

    def transform(self, body, m):
        if not self.t.transform(body, m):
            raise RuntimeError('移動・回転に失敗しました')
        return body


def rot(deg, axis, origin=(0, 0, 0)):
    m = adsk.core.Matrix3D.create()
    m.setToRotation(math.radians(deg), _vec(axis), _pt(origin))
    return m


def rot_then_move(deg, axis, move):
    """原点まわりに回してから平行移動"""
    m = rot(deg, axis)
    t = adsk.core.Matrix3D.create()
    t.translation = _vec((move[0] * MM, move[1] * MM, move[2] * MM))
    m.transformBy(t)
    return m


# =====================================================================
#  胴体 body(組立座標で直接作る)
# =====================================================================
def build_body(g, geo):
    body = None
    for op, shape, y0, y1, name in geo.body_ops():
        tool = g.shape(shape, y0, y1)
        if body is None:
            if op != 'add':
                raise RuntimeError('最初の手順は追加である必要があります')
            body = tool
        elif op == 'add':
            g.union(body, tool)
        else:
            g.cut(body, tool)
    return body


# =====================================================================
#  主翼 wing(ローカル座標: 原点 = 翼根前縁、翼弦線 Z=0)
# =====================================================================
def planform(g, chord, span, r, side, z0, z1):
    """平面形の柱。side=+1 右半分 / -1 左半分 / 0 両側"""
    b2 = span / 2
    ya, yb = (-1.0, b2) if side > 0 else ((-b2, 1.0) if side < 0 else (-b2, b2))
    if r <= 0:
        return g.box(0, chord, ya, yb, z0, z1)
    parts = []
    # 翼端の丸め部を除いた部分
    yin0 = ya if side > 0 else -(b2 - r)
    yin1 = yb if side < 0 else (b2 - r)
    parts.append(g.box(0, chord, yin0, yin1, z0, z1))
    for s in ((1, -1) if side == 0 else (side,)):
        lo, hi = (b2 - r - EPS, b2) if s > 0 else (-b2, -(b2 - r - EPS))
        parts.append(g.box(r, chord, lo, hi, z0, z1))
        cy = s * (b2 - r)
        parts.append(g.cyl((r, cy, z0), (r, cy, z1), r))
    return g.union_all(parts)


def wing_half(g, geo, side):
    c, b, t = P.WING_CHORD, P.WING_SPAN, P.WING_T
    h = geo.CAMBER_H
    b2 = b / 2
    ya, yb = (-1.0, b2 + 1) if side > 0 else (-b2 - 1, 1.0)
    if h > 0:
        R, cz = geo.ARC_R, geo.ARC_CZ
        plate = g.cyl((c / 2, ya, cz), (c / 2, yb, cz), R + t / 2)
        g.cut(plate, g.cyl((c / 2, ya - 1, cz), (c / 2, yb + 1, cz), R - t / 2))
        g.intersect(plate, g.box(0, c, ya, yb, -t, h + t))
    else:
        plate = g.box(0, c, ya, yb, -t / 2, t / 2)
    g.intersect(plate, planform(g, c, b, P.WING_TIP_R, side, -t - 2, h + t + 2))
    # リブ(翼弦線から下面まで。翼端の丸め部とサドルの範囲には置かない)
    sw = P.BODY_T + P.FIT_CLEARANCE + 2 * P.SADDLE_WALL
    if h > 0:
        k = 1
        while k * P.WING_RIB_PITCH + P.WING_RIB_T / 2 <= b2 - P.WING_TIP_R:
            y = side * k * P.WING_RIB_PITCH
            if k * P.WING_RIB_PITCH - P.WING_RIB_T / 2 > sw / 2:
                rib = g.box(1.5, c - 1.5, y - P.WING_RIB_T / 2, y + P.WING_RIB_T / 2, 0, h)
                g.intersect(rib, g.cyl((c / 2, y - 1, geo.ARC_CZ), (c / 2, y + 1, geo.ARC_CZ), geo.ARC_R - t / 2 + EPS))
                g.union(plate, rib)
            k += 1
    # 翼根を軸に上反角
    g.transform(plate, rot(side * P.WING_DIHEDRAL_DEG, (1, 0, 0)))
    return plate


def build_wing_local(g, geo):
    c, t = P.WING_CHORD, P.WING_T
    h = geo.CAMBER_H
    gw = P.BODY_T + P.FIT_CLEARANCE                 # 溝幅
    sw = gw + 2 * P.SADDLE_WALL                     # サドル全幅
    wing = g.union_all([wing_half(g, geo, 1), wing_half(g, geo, -1)])
    # 中央サドル: 翼弦線の下 SADDLE_DEPTH から翼の下面まで
    saddle = g.box(0, c, -sw / 2, sw / 2, -P.SADDLE_DEPTH, h + t)
    if h > 0:
        g.intersect(saddle, g.cyl((c / 2, -sw, geo.ARC_CZ), (c / 2, sw, geo.ARC_CZ), geo.ARC_R - t / 2 + EPS))
    else:
        g.intersect(saddle, g.box(-1, c + 1, -sw, sw, -P.SADDLE_DEPTH, EPS))
    g.union(wing, saddle)
    # 胴体の台座が入る溝(天井 = 翼弦線)
    g.cut(wing, g.box(-1, c + 1, -gw / 2, gw / 2, -P.SADDLE_DEPTH - 1, 0))
    # 前後位置決めの横桟
    xc = P.CROSSBAR_POS * c
    g.union(wing, g.box(xc - P.CROSSBAR_LEN / 2, xc + P.CROSSBAR_LEN / 2, -gw / 2 - EPS, gw / 2 + EPS,
                        -P.CROSSBAR_H, EPS))
    return wing


# =====================================================================
#  水平尾翼 h_tail(ローカル座標: 原点 = 前縁中央、中立面 Z=0)
# =====================================================================
def build_tail_local(g):
    c, b, t = P.HT_CHORD, P.HT_SPAN, P.HT_T
    tail = g.box(0, c, -b / 2, b / 2, -t / 2, t / 2)
    g.intersect(tail, planform(g, c, b, P.HT_TIP_R, 0, -t - 1, t + 1))
    return tail


# =====================================================================
#  Fusion への登録・出力
# =====================================================================
def new_component(design, name):
    try:
        occ = design.rootComponent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    except RuntimeError:
        return None, design.rootComponent          # パーツデザインではコンポーネントを作れない
    occ.component.name = name
    return occ, occ.component


def add_body(design, occ, comp, temp, name):
    if occ:
        occ.activate()
    if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
        bf = comp.features.baseFeatures.add()
        bf.startEdit()
        comp.bRepBodies.add(temp, bf)
        bf.finishEdit()
        bf.name = name
        body = bf.bodies.item(0)
    else:
        body = comp.bRepBodies.add(temp)
    body.name = name
    design.activateRootComponent()
    return body


def export_stl(design, body, path):
    em = design.exportManager
    opt = em.createSTLExportOptions(body, path)
    opt.isBinaryFormat = True
    opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
    opt.sendToPrintUtility = False
    em.execute(opt)


def export_step(design, comp, path):
    em = design.exportManager
    em.execute(em.createSTEPExportOptions(path, comp))


def make_part_docs(app, g, temps, step_dir, keep_open=True):
    """部品ごとに新しいデザインを作り、印刷向きのボディを 1 つだけ入れる。
    step_dir があればそのデザインのルートを STEP で書き出す(= 部品 1 つだけの STEP)"""
    src = app.activeDocument
    for name, temp in temps:
        doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        d = adsk.fusion.Design.cast(doc.products.itemByProductType('DesignProductType'))
        d.fusionUnitsManager.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits
        add_body(d, None, d.rootComponent, g.copy(temp), name)
        app.activeViewport.fit()
        if step_dir:
            export_step(d, d.rootComponent, os.path.join(step_dir, name + '.step'))
        if not keep_open:
            doc.close(False)
    src.activate()


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox('Design ワークスペースを開いてから実行してください。')
            return
        importlib.reload(P)          # パラメータを書き換えて再実行したときに反映させる
        importlib.reload(GG)
        geo = GG.Geom(P)
        errs = check_params(geo)
        if errs:
            ui.messageBox('パラメータを見直してください:\n- ' + '\n- '.join(errs))
            return
        design.fusionUnitsManager.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits

        g = Geo()
        body_t = build_body(g, geo)
        wing_l = build_wing_local(g, geo)
        tail_l = build_tail_local(g)

        # ---- 組立状態 -------------------------------------------------
        wing_a = g.transform(g.copy(wing_l), rot_then_move(P.WING_INCIDENCE_DEG, (0, 1, 0), (P.WING_LE_X, 0, P.WING_Z)))
        tail_a = g.transform(g.copy(tail_l), rot_then_move(P.HT_INCIDENCE_DEG, (0, 1, 0), (geo.HT_LE_X, 0, P.HT_Z)))
        assembled = {}
        for name, temp in (('body', body_t), ('wing', wing_a), ('h_tail', tail_a)):
            occ, comp = new_component(design, COMPONENT_PREFIX + name)
            assembled[name] = add_body(design, occ, comp, g.copy(temp), name)

        # ---- 印刷向き -------------------------------------------------
        #  body  : 横倒し(Y- 側の面をベッドへ。垂直尾翼の薄い部分もベッド側にそろっている)
        #  wing  : 後縁を下に立てる(造形方向 = 後縁 → 前縁。キャンバー面の傾きは 45° より十分小さい)
        #  h_tail: 平置き
        p_body = g.transform(g.copy(body_t), rot_then_move(90, (1, 0, 0), (0, 0, P.BODY_T / 2)))
        p_wing = g.transform(g.copy(wing_l), rot_then_move(90, (0, 1, 0), (-60, 0, P.WING_CHORD)))
        p_tail = g.transform(g.copy(tail_l), rot_then_move(0, (0, 0, 1), (0, P.HT_SPAN / 2 + 25, P.HT_T / 2)))
        occ, comp = new_component(design, COMPONENT_PREFIX + 'print_layout')
        printed = {}
        for name, temp in (('body', p_body), ('wing', p_wing), ('h_tail', p_tail)):
            printed[name] = add_body(design, occ, comp, temp, name + '_print')
        if occ:
            occ.isLightBulbOn = False
        app.activeViewport.fit()
        print_temps = (('body', p_body), ('wing', p_wing), ('h_tail', p_tail))

        # ---- 質量・重心(PLA 換算) ------------------------------------
        mp = {}
        lines = ['3 パーツを生成しました(PLA %.2f g/cm³、中実として計算)。' % P.PLA_DENSITY]
        total = 0.0
        for name, body in assembled.items():
            vol = body.volume                                  # cm^3
            cg = body.physicalProperties.centerOfMass
            mp[name] = dict(volume_cm3=vol, mass_g=vol * P.PLA_DENSITY,
                            cg_mm=[cg.x * 10, cg.y * 10, cg.z * 10])
            total += vol * P.PLA_DENSITY
            lines.append('  %-7s 約 %5.2f g   重心 X=%.1f mm' % (name, vol * P.PLA_DENSITY, cg.x * 10))
        lines.append('  合計    約 %5.2f g(おもり別)' % total)

        if EXPORT_STL or EXPORT_STEP:
            os.makedirs(EXPORT_DIR, exist_ok=True)
        if PART_DOCS or EXPORT_STEP:
            make_part_docs(app, g, print_temps, EXPORT_DIR if EXPORT_STEP else None, keep_open=PART_DOCS)
            if PART_DOCS:
                lines.append('部品ごとのデザインを 3 つ開きました(未保存、印刷向き。タブ「無題」× 3 = body / wing / h_tail の順)')
            if EXPORT_STEP:
                lines.append('STEP: ' + EXPORT_DIR + ' に body.step / wing.step / h_tail.step(印刷向き)')
        if EXPORT_STL:
            for name in assembled:
                export_stl(design, printed[name], os.path.join(EXPORT_DIR, name + '.stl'))
                export_stl(design, assembled[name], os.path.join(EXPORT_DIR, name + '_assembled.stl'))
            with open(os.path.join(EXPORT_DIR, 'mass_properties.json'), 'w', encoding='utf-8') as f:
                json.dump(mp, f, ensure_ascii=False, indent=2)
            lines.append('')
            lines.append('出力先: ' + EXPORT_DIR)
            lines.append('  body.stl / wing.stl / h_tail.stl … 印刷向き')
            lines.append('  *_assembled.stl … 組立状態')
            lines.append('  mass_properties.json … sim/flight_sim.py --mass に渡す')
        lines.append('')
        lines.append('印刷: body=1 枚板(横倒し)/ wing=後縁を下に立てる・ブリム推奨・壁 2 周 / h_tail=平置き')
        lines.append('組立: 主翼を台座に上からかぶせる → 水平尾翼をスロットへ横から差し込み中央で接着')
        lines.append('      → 機首の穴におもりを入れ、シミュレーションの重心位置に合わせる')
        ui.messageBox('\n'.join(lines))

    except Exception:
        if ui:
            ui.messageBox('失敗しました:\n{}'.format(traceback.format_exc()))
