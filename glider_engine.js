/*
 * ゴム発射式 3D プリント・グライダー 計算エンジン(ブラウザ / Node 共通)
 *
 *   sim/glider_model.py・sim/flight_sim.py と fusion/rubber_glider/glider_geom.py の移植。
 *   既定値 DEFAULTS は fusion/rubber_glider/glider_params.py と同じ。
 *   python と同じ結果になることは sim/test_web_engine.py で確かめる。
 *
 *   座標系(CAD と同じ): x 後ろ(機首 0)・y 右・z 上。単位は mm / g で受け取り、内部は SI。
 */
(function (root) {
  'use strict';

  const RHO = 1.204, NU = 1.51e-5, G = 9.80665;
  const deg = (r) => r * 180 / Math.PI, rad = (d) => d * Math.PI / 180;

  const DEFAULTS = {
    PLA_DENSITY: 1.24, FIT_CLEARANCE: 0.3, MIN_WALL: 0.8,
    BODY_LEN: 200.0, BODY_T: 2.0, BOOM_H_FRONT: 9.0, BOOM_H_REAR: 5.0, TRUSS_FLANGE: 1.6, TRUSS_WEB: 1.2,
    NOSE_CX: 13.0, NOSE_CZ: -4.5, NOSE_R: 13.0, BALLAST_D: 18.0,
    HOOK_X: 32.0, HOOK_DROP: 5.0, HOOK_LEN: 6.0, HOOK_NOTCH_DEPTH: 1.5, HOOK_NOTCH_Z: 2.0, HOOK_CHAMFER: 1.5,
    FIN_ROOT: 38.0, FIN_TIP: 18.0, FIN_H: 34.0, FIN_T: 0.6,
    WING_LE_X: 60.0, WING_Z: 2.5, WING_INCIDENCE_DEG: 2.0, WING_SPAN: 260.0, WING_CHORD: 52.0,
    WING_CAMBER: 0.03, WING_T: 1.0, WING_TIP_R: 22.0, WING_DIHEDRAL_DEG: 6.0, WING_RIB_T: 0.8,
    WING_RIB_PITCH: 35.0, SADDLE_DEPTH: 5.0, SADDLE_WALL: 1.0, CROSSBAR_POS: 0.5, CROSSBAR_LEN: 8.0,
    CROSSBAR_H: 1.5,
    HT_SPAN: 120.0, HT_CHORD: 36.0, HT_T: 0.4, HT_TIP_R: 12.0, HT_INCIDENCE_DEG: 2.1, HT_Z: -2.3,
    HT_TE_MARGIN: 2.0,
    RUBBER_LOOP_D: 80.0, RUBBER_WIDTH: 5.0, RUBBER_THICK: 1.0, RUBBER_STRANDS: 2, RUBBER_E_MPA: 1.5,
    RUBBER_EFFICIENCY: 0.80, RUBBER_DENSITY: 1.0, PULL: 300.0, LAUNCH_ANGLE_DEG: 10.0, LAUNCH_HEIGHT: 1600.0,
    STATIC_MARGIN: 0.06, BALLAST_DENSITY: 11.3, BALLAST_MASS: null,
  };

  function derived(P) {
    return {
      HT_LE_X: P.BODY_LEN - P.HT_TE_MARGIN - P.FIT_CLEARANCE / 2 - P.HT_CHORD * Math.cos(rad(P.HT_INCIDENCE_DEG)),
      WING_CAMBER_H: P.WING_CAMBER * P.WING_CHORD,
      RUBBER_L0: Math.PI * P.RUBBER_LOOP_D / 2,
    };
  }

  // ===================================================================
  //  ジオメトリ(glider_geom.py)
  // ===================================================================
  function rotY(x, z, d) {
    const a = rad(d), c = Math.cos(a), s = Math.sin(a);
    return [x * c + z * s, -x * s + z * c];
  }

  class Geom {
    constructor(P) {
      this.P = P;
      const d = derived(P);
      this.HT_LE_X = d.HT_LE_X;
      this.CAMBER_H = d.WING_CAMBER_H;
      const c = P.WING_CHORD, h = this.CAMBER_H;
      if (h > 1e-9) { this.ARC_R = (c * c / 4 + h * h) / (2 * h); this.ARC_CZ = h - this.ARC_R; }
      else { this.ARC_R = null; this.ARC_CZ = null; }
    }
    wingLocalDihedral(x, y, z) {
      const g = rad(this.P.WING_DIHEDRAL_DEG) * (y >= 0 ? 1 : -1), c = Math.cos(g), s = Math.sin(g);
      return [x, y * c - z * s, y * s + z * c];
    }
    wingToAsm(x, y, z) {
      const [x2, z2] = rotY(x, z, this.P.WING_INCIDENCE_DEG);
      return [x2 + this.P.WING_LE_X, y, z2 + this.P.WING_Z];
    }
    tailToAsm(x, y, z) {
      const [x2, z2] = rotY(x, z, this.P.HT_INCIDENCE_DEG);
      return [x2 + this.HT_LE_X, y, z2 + this.P.HT_Z];
    }
    camberZ(x) {
      if (this.ARC_R === null) return 0;
      const dx = x - this.P.WING_CHORD / 2;
      return this.ARC_CZ + Math.sqrt(Math.max(this.ARC_R * this.ARC_R - dx * dx, 0));
    }
    static planformLE(y, span, r) {
      const ay = Math.abs(y), y0 = span / 2 - r;
      if (r <= 0 || ay <= y0) return 0;
      const dy = Math.min(ay - y0, r);
      return r - Math.sqrt(Math.max(r * r - dy * dy, 0));
    }
    boomBottom(x) {
      const P = this.P;
      return -(P.BOOM_H_FRONT + (P.BOOM_H_REAR - P.BOOM_H_FRONT) * x / P.BODY_LEN);
    }
    bodyOps() {
      const P = this.P, L = P.BODY_LEN, y0 = -P.BODY_T / 2, y1 = P.BODY_T / 2, Y0 = y0 - 1, Y1 = y1 + 1;
      const bb = (x) => this.boomBottom(x), ops = [];
      const xs = P.NOSE_CX;
      ops.push(['add', ['poly', [[xs, 0], [L, 0], [L, bb(L)], [xs, bb(xs)]]], y0, y1, 'boom']);
      ops.push(['add', ['circle', P.NOSE_CX, P.NOSE_CZ, P.NOSE_R], y0, y1, 'nose']);
      const le = this.wingToAsm(0, 0, 0), te = this.wingToAsm(P.WING_CHORD, 0, 0);
      ops.push(['add', ['poly', [[le[0], -1], [te[0], -1], [te[0], te[2]], [le[0], le[2]]]], y0, y1, 'pylon']);
      const hx0 = P.HOOK_X - P.HOOK_LEN / 2, hx1 = P.HOOK_X + P.HOOK_LEN / 2, hzb = bb(P.HOOK_X) - P.HOOK_DROP;
      ops.push(['add', ['poly', [[hx0, bb(hx0) + 1], [hx0, hzb], [hx1, hzb], [hx1, bb(hx1) + 1]]], y0, y1, 'hook']);
      ops.push(['add', ['poly', [[L - P.FIN_ROOT, -1], [L, -1], [L, P.FIN_H], [L - P.FIN_TIP, P.FIN_H]]], y0, y0 + P.FIN_T, 'fin']);
      const za = [P.NOSE_CX + P.NOSE_R + 2, Math.min(le[0], hx0) - 3], zb = [te[0] + 3, this.HT_LE_X - 3];
      for (const [a, b] of [za, zb]) for (const tri of this.trussHoles(a, b)) ops.push(['cut', ['poly', tri], Y0, Y1, 'truss']);
      ops.push(['cut', ['circle', P.NOSE_CX, P.NOSE_CZ, P.BALLAST_D / 2], Y0, Y1, 'ballast_hole']);
      ops.push(['cut', ['poly', diamond(hx1, bb(hx1) - P.HOOK_NOTCH_Z, P.HOOK_NOTCH_DEPTH)], Y0, Y1, 'hook_notch']);
      if (P.HOOK_CHAMFER > 0) ops.push(['cut', ['poly', diamond(hx0, hzb, P.HOOK_CHAMFER)], Y0, Y1, 'hook_chamfer']);
      const clr = P.FIT_CLEARANCE, xc = P.CROSSBAR_POS * P.WING_CHORD, hl = (P.CROSSBAR_LEN + clr) / 2;
      let rect = [[xc - hl, -(P.CROSSBAR_H + clr / 2)], [xc + hl, -(P.CROSSBAR_H + clr / 2)], [xc + hl, 5], [xc - hl, 5]];
      ops.push(['cut', ['poly', rect.map(([x, z]) => { const p = this.wingToAsm(x, 0, z); return [p[0], p[2]]; })], Y0, Y1, 'crossbar_notch']);
      const ht = (P.HT_T + clr) / 2;
      rect = [[-clr / 2, -ht], [P.HT_CHORD + clr / 2, -ht], [P.HT_CHORD + clr / 2, ht], [-clr / 2, ht]];
      ops.push(['cut', ['poly', rect.map(([x, z]) => { const p = this.tailToAsm(x, 0, z); return [p[0], p[2]]; })], Y0, Y1, 'tail_slot']);
      return ops;
    }
    trussHoles(xa, xb) {
      const P = this.P;
      if (xb - xa < 8) return [];
      const d = P.TRUSS_WEB / 2, f = P.TRUSS_FLANGE - d;
      const top = () => -f, bot = (x) => this.boomBottom(x) + f;
      const hmid = top() - bot((xa + xb) / 2);
      if (hmid < 2.5 * P.TRUSS_WEB) return [];
      const n = Math.max(1, pyRound((xb - xa) / (1.1 * hmid)));
      const xs = [], pts = [];
      for (let i = 0; i <= n; i++) { const x = xa + (xb - xa) * i / n; xs.push(x); pts.push([x, i % 2 === 0 ? top(x) : bot(x)]); }
      const tris = [[[xa, bot(xa)], pts[1], pts[0]]];
      for (let k = 0; k < n - 1; k++) tris.push([pts[k], pts[k + 1], pts[k + 2]]);
      const lastTop = n % 2 === 0;
      tris.push([pts[n - 1], pts[n], lastTop ? [xb, bot(xb)] : [xb, top(xb)]]);
      return tris.map((t) => shrinkTriangle(t, d)).filter(Boolean);
    }
  }

  // Python の round() は偶数丸め。三角穴の個数を一致させるため合わせる
  function pyRound(v) {
    const f = Math.floor(v), r = v - f;
    if (Math.abs(r - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1;
    return Math.round(v);
  }

  function diamond(x, z, a) { return [[x + a, z], [x, z + a], [x - a, z], [x, z - a]]; }

  function shrinkTriangle(t, d) {
    const [[ax, az], [bx, bz], [cx, cz]] = t;
    const a = Math.hypot(bx - cx, bz - cz), b = Math.hypot(ax - cx, az - cz), c = Math.hypot(ax - bx, az - bz);
    const per = a + b + c, area = Math.abs((bx - ax) * (cz - az) - (cx - ax) * (bz - az)) / 2;
    if (per < 1e-9 || area < 1e-9) return null;
    const r = 2 * area / per;
    if (r < d + 0.6) return null;
    const ix = (a * ax + b * bx + c * cx) / per, iz = (a * az + b * bz + c * cz) / per, k = (r - d) / r;
    return t.map(([px, pz]) => [ix + (px - ix) * k, iz + (pz - iz) * k]);
  }

  function polyCCW(pts) {
    let s = 0;
    for (let i = 0; i < pts.length; i++) {
      const [x0, z0] = pts[i], [x1, z1] = pts[(i + 1) % pts.length];
      s += x0 * z1 - x1 * z0;
    }
    return s > 0 ? pts.slice() : pts.slice().reverse();
  }

  // ===================================================================
  //  質量(点群の 0〜2 次モーメントだけ持つ)
  // ===================================================================
  class MassAcc {
    constructor(name) { this.name = name; this.m = 0; this.sx = 0; this.sz = 0; this.sxx = 0; this.szz = 0; this.sy = 0; }
    add(p, m) {
      this.m += m; this.sx += m * p[0]; this.sy += m * p[1]; this.sz += m * p[2];
      this.sxx += m * p[0] * p[0]; this.szz += m * p[2] * p[2];
    }
    get mass() { return this.m; }
    get cg() { return [this.sx / this.m, this.sy / this.m, this.sz / this.m]; }
    iyyAbout(c) {
      return this.sxx - 2 * c[0] * this.sx + c[0] * c[0] * this.m + this.szz - 2 * c[2] * this.sz + c[2] * c[2] * this.m;
    }
  }

  function insideShape(shape, x, z) {
    if (shape[0] === 'circle') { const [, cx, cz, r] = shape; return (x - cx) ** 2 + (z - cz) ** 2 <= r * r; }
    const pts = shape.ccw || (shape.ccw = polyCCW(shape[1]));
    for (let i = 0; i < pts.length; i++) {
      const [x0, z0] = pts[i], [x1, z1] = pts[(i + 1) % pts.length];
      if ((x1 - x0) * (z - z0) - (z1 - z0) * (x - x0) < 0) return false;
    }
    return true;
  }

  function bodyMass(P, geo, h = 0.25, hy = 0.2) {
    const ops = geo.bodyOps();
    const xmin = P.NOSE_CX - P.NOSE_R - 1, xmax = P.BODY_LEN + 1;
    const zmin = Math.min(geo.boomBottom(P.HOOK_X) - P.HOOK_DROP, P.NOSE_CZ - P.NOSE_R) - 1;
    const zmax = Math.max(P.FIN_H, P.WING_Z) + 1;
    // np.arange(start, stop, step) の個数 = ceil((stop - start) / step)
    const nx = Math.ceil((xmax - xmin) / h), nz = Math.ceil((zmax - zmin) / h), ny = Math.ceil(P.BODY_T / hy);
    const ys = []; for (let j = 0; j < ny; j++) ys.push(-P.BODY_T / 2 + (j + 0.5) * hy);
    // 各操作の y 範囲をビットマスクにする
    const ymask = ops.map(([, , y0, y1]) => { let m = 0; ys.forEach((y, j) => { if (y >= y0 && y <= y1) m |= (1 << j); }); return m; });
    const full = (1 << ny) - 1;
    const acc = new MassAcc('body');
    const dm = P.PLA_DENSITY * h * h * hy * 1e-3;
    let side = 0;
    // 外接箱で絞り込む
    const bbox = ops.map(([, s]) => s[0] === 'circle' ? [s[1] - s[3], s[1] + s[3], s[2] - s[3], s[2] + s[3]]
      : [Math.min(...s[1].map((p) => p[0])), Math.max(...s[1].map((p) => p[0])), Math.min(...s[1].map((p) => p[1])), Math.max(...s[1].map((p) => p[1]))]);
    for (let i = 0; i < nx; i++) {
      const x = xmin + (i + 0.5) * h;
      for (let k = 0; k < nz; k++) {
        const z = zmin + (k + 0.5) * h;
        let occ = 0;
        for (let o = 0; o < ops.length; o++) {
          const b = bbox[o];
          if (x < b[0] || x > b[1] || z < b[2] || z > b[3]) continue;
          if (!insideShape(ops[o][1], x, z)) continue;
          if (ops[o][0] === 'add') occ |= ymask[o]; else occ &= ~ymask[o] & full;
        }
        if (!occ) continue;
        side += h * h;
        for (let j = 0; j < ny; j++) if (occ & (1 << j)) acc.add([x, ys[j], z], dm);
      }
    }
    return { item: acc, sideArea: side };
  }

  function wingMass(P, geo, n = 120) {
    const c = P.WING_CHORD, b = P.WING_SPAN, t = P.WING_T, rho = P.PLA_DENSITY * 1e-3;
    const acc = new MassAcc('wing'), dy = b / (n * 2);
    for (let a = 0; a < n * 2; a++) {
      const y = (a + 0.5) / (n * 2) * b - b / 2;
      const xle = Geom.planformLE(y, b, P.WING_TIP_R), dx = (c - xle) / 40;
      for (let i = 0; i < 40; i++) {
        const x = xle + (i + 0.5) / 40 * (c - xle), z = geo.camberZ(x);
        const slope = geo.ARC_R === null ? 0 : (c / 2 - x) / Math.sqrt(geo.ARC_R ** 2 - (x - c / 2) ** 2);
        acc.add(geo.wingToAsm(...geo.wingLocalDihedral(x, y, z)), rho * t * dx * dy * Math.sqrt(1 + slope * slope));
      }
    }
    const sw = P.BODY_T + P.FIT_CLEARANCE + 2 * P.SADDLE_WALL;
    const xs = []; for (let i = 0; i < 60; i++) xs.push(1.5 + (c - 3) * i / 59);
    let dx = xs[1] - xs[0];
    for (let k = 1; k * P.WING_RIB_PITCH + P.WING_RIB_T / 2 <= b / 2 - P.WING_TIP_R; k++) {
      const y = k * P.WING_RIB_PITCH;
      if (y - P.WING_RIB_T / 2 <= sw / 2) continue;
      for (const s of [1, -1]) for (const x of xs) {
        const hz = geo.camberZ(x) - t / 2;
        if (hz > 0) acc.add(geo.wingToAsm(...geo.wingLocalDihedral(x, s * y, hz / 2)), rho * P.WING_RIB_T * hz * dx);
      }
    }
    const gw = P.BODY_T + P.FIT_CLEARANCE;
    const xs2 = []; for (let i = 0; i < 80; i++) xs2.push(0.5 + (c - 1) * i / 79);
    dx = xs2[1] - xs2[0];
    for (const x of xs2) {
      const top = geo.camberZ(x) - t / 2, hw = top + P.SADDLE_DEPTH;
      for (const yy of [-(gw + P.SADDLE_WALL) / 2, (gw + P.SADDLE_WALL) / 2]) acc.add(geo.wingToAsm(x, yy, top - hw / 2), rho * P.SADDLE_WALL * hw * dx);
      if (top > 0) acc.add(geo.wingToAsm(x, 0, top / 2), rho * gw * top * dx);
    }
    acc.add(geo.wingToAsm(P.CROSSBAR_POS * c, 0, -P.CROSSBAR_H / 2), rho * gw * P.CROSSBAR_LEN * P.CROSSBAR_H);
    return acc;
  }

  function tailMass(P, geo, n = 60) {
    const c = P.HT_CHORD, b = P.HT_SPAN, t = P.HT_T, rho = P.PLA_DENSITY * 1e-3, acc = new MassAcc('h_tail'), dy = b / n;
    for (let a = 0; a < n; a++) {
      const y = (a + 0.5) * dy - b / 2, xle = Geom.planformLE(y, b, P.HT_TIP_R), dx = (c - xle) / 20;
      for (let i = 0; i < 20; i++) acc.add(geo.tailToAsm(xle + (i + 0.5) * dx, y, 0), rho * t * dx * dy);
    }
    return acc;
  }

  // ===================================================================
  //  渦格子法(VLM)
  // ===================================================================
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (a) => Math.sqrt(dot(a, a));

  // 線分渦 A→B(循環 1)が点 p に誘起する速度を out に足す
  function segVel(p, A, B, core, out, k) {
    const r1x = p[0] - A[0], r1y = p[1] - A[1], r1z = p[2] - A[2];
    const r2x = p[0] - B[0], r2y = p[1] - B[1], r2z = p[2] - B[2];
    const r0x = B[0] - A[0], r0y = B[1] - A[1], r0z = B[2] - A[2];
    const cx = r1y * r2z - r1z * r2y, cy = r1z * r2x - r1x * r2z, cz = r1x * r2y - r1y * r2x;
    const cr2 = cx * cx + cy * cy + cz * cz;
    const n1 = Math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z), n2 = Math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z);
    const L2 = r0x * r0x + r0y * r0y + r0z * r0z;
    if (!(cr2 > core * core * L2 && n1 > core && n2 > core)) return;
    const f = (r0x * (r1x / n1 - r2x / n2) + r0y * (r1y / n1 - r2y / n2) + r0z * (r1z / n1 - r2z / n2)) / (4 * Math.PI * cr2) * k;
    out[0] += cx * f; out[1] += cy * f; out[2] += cz * f;
  }

  function horseshoeVel(p, A, B, far, core, out) {
    const Af = [A[0] + far, A[1], A[2]], Bf = [B[0] + far, B[1], B[2]];
    segVel(p, Af, A, core, out, 1); segVel(p, A, B, core, out, 1); segVel(p, B, Bf, core, out, 1);
  }

  function chordTangent(g, i, j, frac) {
    const nc = g.length - 1;
    const line = g.map((row) => mul(add(row[j], row[j + 1]), 0.5));
    if (nc < 2) return sub(line[1], line[0]);
    const k0 = Math.min(Math.max(frac < 0.5 ? i - 1 : i, 0), nc - 2);
    const pts = line.slice(k0, k0 + 3);
    const t = [0, norm(sub(pts[1], pts[0]))]; t.push(t[1] + norm(sub(pts[2], pts[1])));
    const ti = t[i - k0] + frac * (t[i - k0 + 1] - t[i - k0]);
    const [t0, t1, t2] = t;
    const d0 = (2 * ti - t1 - t2) / ((t0 - t1) * (t0 - t2));
    const d1 = (2 * ti - t0 - t2) / ((t1 - t0) * (t1 - t2));
    const d2 = (2 * ti - t0 - t1) / ((t2 - t0) * (t2 - t1));
    return add(add(mul(pts[0], d0), mul(pts[1], d1)), mul(pts[2], d2));
  }

  function spanStations(nh) {
    const out = [];
    for (let i = 0; i <= nh; i++) { const u = i / nh; out.push(0.5 * Math.sin(0.5 * Math.PI * u) + 0.5 * u); }
    return out;
  }
  function cosSpacing(n) { const o = []; for (let i = 0; i <= n; i++) o.push(0.5 * (1 - Math.cos(Math.PI * i / n))); return o; }

  function makeGrid(nc, nh, span, fn) {
    const eta = spanStations(nh).map((e) => e * span / 2);
    const ys = eta.slice().reverse().map((e) => -e).concat(eta.slice(1));
    const s = cosSpacing(nc);
    return s.map((si) => ys.map((y) => fn(si, y).map((v) => v * 1e-3)));
  }
  function wingGrid(P, geo, nc = 6, nh = 20) {
    const c = P.WING_CHORD, b = P.WING_SPAN;
    return makeGrid(nc, nh, b, (si, y) => {
      const xle = Geom.planformLE(y, b, P.WING_TIP_R), x = xle + si * (c - xle);
      return geo.wingToAsm(...geo.wingLocalDihedral(x, y, geo.camberZ(x)));
    });
  }
  function tailGrid(P, geo, nc = 4, nh = 8) {
    const c = P.HT_CHORD, b = P.HT_SPAN;
    return makeGrid(nc, nh, b, (si, y) => { const xle = Geom.planformLE(y, b, P.HT_TIP_R); return geo.tailToAsm(xle + si * (c - xle), y, 0); });
  }

  function makeCamberedPlatePolar(camber) {
    const clOpt = 13.7 * camber;
    return [(cl, re) => Math.min(Math.max(0.020 * Math.sqrt(6e4 / Math.max(re, 1e3)), 0.012), 0.08) + 0.035 * (cl - clOpt) ** 2,
      0.75 + 8.75 * camber];
  }
  function polarFlatPlate(cl, re) {
    return Math.min(Math.max(0.018 * Math.sqrt(6e4 / Math.max(re, 1e3)), 0.010), 0.08) + 0.06 * cl * cl;
  }

  // 連立一次方程式(部分ピボット付きガウス消去で逆行列)
  function invert(A, n) {
    const M = new Float64Array(n * 2 * n);
    for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) M[i * 2 * n + j] = A[i * n + j]; M[i * 2 * n + n + i] = 1; }
    const w = 2 * n;
    for (let c = 0; c < n; c++) {
      let p = c, best = Math.abs(M[c * w + c]);
      for (let r = c + 1; r < n; r++) { const v = Math.abs(M[r * w + c]); if (v > best) { best = v; p = r; } }
      if (p !== c) for (let k = 0; k < w; k++) { const t = M[c * w + k]; M[c * w + k] = M[p * w + k]; M[p * w + k] = t; }
      const d = M[c * w + c];
      for (let k = 0; k < w; k++) M[c * w + k] /= d;
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r * w + c];
        if (f === 0) continue;
        for (let k = c; k < w; k++) M[r * w + k] -= f * M[c * w + k];
      }
    }
    const inv = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) inv[i * n + j] = M[i * w + n + j];
    return inv;
  }
  function matvec(A, x, n) { const y = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0; const o = i * n; for (let j = 0; j < n; j++) s += A[o + j] * x[j]; y[i] = s; } return y; }

  class Aero {
    constructor(surfaces, cg, body, far = 30, core = 5e-4) {
      this.surfaces = surfaces; this.body = body;
      const A = [], B = [], CP = [], N = [], AREA = [], STRIP = [], CH = [], CEN = [], SS = [];
      let sid = 0;
      surfaces.forEach((s, si) => {
        const g = s.grid, nc = g.length - 1, ns = g[0].length - 1;
        for (let j = 0; j < ns; j++) {
          CH.push(norm(sub(g[nc][j], g[0][j])) * 0.5 + norm(sub(g[nc][j + 1], g[0][j + 1])) * 0.5);
          for (let i = 0; i < nc; i++) {
            const p00 = g[i][j], p10 = g[i + 1][j], p01 = g[i][j + 1], p11 = g[i + 1][j + 1];
            A.push(add(p00, mul(sub(p10, p00), 0.25))); B.push(add(p01, mul(sub(p11, p01), 0.25)));
            const a3 = add(p00, mul(sub(p10, p00), 0.75)), b3 = add(p01, mul(sub(p11, p01), 0.75));
            CP.push(mul(add(a3, b3), 0.5));
            const T = chordTangent(g, i, j, 0.75), Sv = mul(add(sub(p01, p00), sub(p11, p10)), 0.5);
            let n = cross(T, Sv); if (n[2] < 0) n = mul(n, -1);
            AREA.push(0.5 * norm(cross(sub(p11, p00), sub(p01, p10))));
            CEN.push(mul(add(add(p00, p10), add(p01, p11)), 0.25));
            N.push(mul(n, 1 / norm(n))); STRIP.push(sid);
          }
          SS.push(si); sid++;
        }
      });
      Object.assign(this, { A, B, CP, N, area: AREA, strip: STRIP, nstrip: sid, stripChord: CH, stripSurface: SS });
      const np = A.length; this.np = np;
      this.MID = A.map((a, i) => mul(add(a, B[i]), 0.5)); this.L = A.map((a, i) => sub(B[i], a));
      const cnt = new Array(sid).fill(0), sp = [...Array(sid)].map(() => [0, 0, 0]), sa = new Array(sid).fill(0);
      const sc = [...Array(sid)].map(() => [0, 0, 0]), sn = [...Array(sid)].map(() => [0, 0, 0]);
      for (let i = 0; i < np; i++) {
        const s = STRIP[i]; cnt[s]++; sa[s] += AREA[i];
        for (let k = 0; k < 3; k++) { sp[s][k] += this.MID[i][k]; sc[s][k] += CEN[i][k] * AREA[i]; sn[s][k] += N[i][k] * AREA[i]; }
      }
      this.stripArea = sa;
      this.stripPt = sp.map((p, s) => mul(p, 1 / cnt[s]));
      this.stripCen = sc.map((p, s) => mul(p, 1 / sa[s]));
      this.stripN = sn.map((v) => mul(v, 1 / norm(v)));
      this.clmax = SS.map((si) => surfaces[si].clmax);
      // 影響係数
      const AIC = new Float64Array(np * np), AMID = new Float64Array(np * np * 3), tmp = [0, 0, 0];
      for (let i = 0; i < np; i++) for (let j = 0; j < np; j++) {
        tmp[0] = tmp[1] = tmp[2] = 0; horseshoeVel(CP[i], A[j], B[j], far, core, tmp); AIC[i * np + j] = dot(tmp, N[i]);
        tmp[0] = tmp[1] = tmp[2] = 0; horseshoeVel(this.MID[i], A[j], B[j], far, core, tmp);
        const o = (i * np + j) * 3; AMID[o] = tmp[0]; AMID[o + 1] = tmp[1]; AMID[o + 2] = tmp[2];
      }
      this.AMID = AMID; this.inv = invert(AIC, np);
      this.setCG(cg);
    }
    uq(r) { const d = sub(r, this.cg); return [-d[2], 0, d[0]]; }
    amid(G) {
      const np = this.np, out = new Float64Array(np * 3);
      for (let i = 0; i < np; i++) {
        let x = 0, y = 0, z = 0; const o = i * np * 3;
        for (let j = 0; j < np; j++) { const g = G[j]; if (g === 0) continue; const k = o + j * 3; x += this.AMID[k] * g; y += this.AMID[k + 1] * g; z += this.AMID[k + 2] * g; }
        out[i * 3] = x; out[i * 3 + 1] = y; out[i * 3 + 2] = z;
      }
      return out;
    }
    setCG(cg) {
      this.cg = cg.slice();
      const np = this.np;
      this.Gx = matvec(this.inv, Float64Array.from(this.N, (n) => -n[0]), np);
      this.Gz = matvec(this.inv, Float64Array.from(this.N, (n) => -n[2]), np);
      this.Gq = matvec(this.inv, Float64Array.from(this.N.map((n, i) => -dot(this.uq(this.CP[i]), n))), np);
      this.Ux = this.amid(this.Gx); this.Uz = this.amid(this.Gz); this.Uq = this.amid(this.Gq);
      this.UQ_MID = this.MID.map((r) => this.uq(r));
      this.UQ_STRIP = this.stripPt.map((r) => this.uq(r));
      this.UQ_CEN = this.stripCen.map((r) => this.uq(r));
      this.bodyArm = sub(this.body.center_m, this.cg);
    }
    // 機体軸の力 F[3]・モーメント M[3]。(ux, uz) は機体から見た空気の速度、q はピッチ角速度
    force(ux, uz, q) {
      const np = this.np, ns = this.nstrip, st = this.strip;
      let G = new Float64Array(np), Uind = new Float64Array(np * 3);
      for (let i = 0; i < np; i++) G[i] = ux * this.Gx[i] + uz * this.Gz[i] + q * this.Gq[i];
      for (let k = 0; k < np * 3; k++) Uind[k] = ux * this.Ux[k] + uz * this.Uz[k] + q * this.Uq[k];
      const Us = this.UQ_STRIP.map((u) => [ux + q * u[0], q * u[1], uz + q * u[2]]);
      const Vs = Us.map((u) => Math.max(norm(u), 1e-6));
      const Gs = new Float64Array(ns); for (let i = 0; i < np; i++) Gs[st[i]] += G[i];
      const clLin = Array.from(Gs, (g, s) => 2 * g / (Vs[s] * this.stripChord[s]));
      const over = clLin.map((c, s) => Math.abs(c) > this.clmax[s]);
      const cl = clLin.slice();
      if (over.some(Boolean)) {
        const f = clLin.map((c, s) => over[s] ? this.clmax[s] / Math.abs(c) : 1);
        const dG = new Float64Array(np); for (let i = 0; i < np; i++) dG[i] = G[i] * (f[st[i]] - 1);
        const du = this.amid(dG);
        for (let i = 0; i < np; i++) G[i] += dG[i];
        for (let k = 0; k < np * 3; k++) Uind[k] += du[k];
        for (let s = 0; s < ns; s++) cl[s] = clLin[s] * f[s];
      }
      // 大迎角の重み
      const w = new Array(ns);
      const Fpost = [];
      for (let s = 0; s < ns; s++) {
        const u = this.UQ_CEN[s], Uc = [ux + q * u[0], q * u[1], uz + q * u[2]];
        const Vc = Math.max(norm(Uc), 1e-6), un = dot(Uc, this.stripN[s]);
        let a = deg(Math.asin(Math.min(Math.max(Math.abs(un) / Vc, 0), 1)));
        if (Uc[0] < 0) a = 180 - a;
        const x = Math.min(Math.max((a - 20) / 15, 0), 1);
        w[s] = x * x * (3 - 2 * x);
        Fpost.push(mul(this.stripN[s], 0.6 * RHO * Vc * un * this.stripArea[s] * w[s]));
      }
      const Ftot = [0, 0, 0], M = [0, 0, 0], cg = this.cg;
      for (let i = 0; i < np; i++) {
        const uq = this.UQ_MID[i];
        const Um = [ux + q * uq[0] + Uind[i * 3], q * uq[1] + Uind[i * 3 + 1], uz + q * uq[2] + Uind[i * 3 + 2]];
        const F = mul(cross(Um, this.L[i]), RHO * G[i] * (1 - w[st[i]]));
        Ftot[0] += F[0]; Ftot[1] += F[1]; Ftot[2] += F[2];
        const m = cross(sub(this.MID[i], cg), F); M[0] += m[0]; M[1] += m[1]; M[2] += m[2];
      }
      for (let s = 0; s < ns; s++) {
        const surf = this.surfaces[this.stripSurface[s]];
        const re = Vs[s] * this.stripChord[s] / NU;
        let cd = surf.polar(cl[s], re);
        if (over[s]) cd += 1.8 * Math.sin(Math.min((Math.abs(clLin[s]) - this.clmax[s]) / (2 * Math.PI), Math.PI / 2)) ** 2;
        const Dp = mul(Us[s], 0.5 * RHO * Vs[s] * this.stripArea[s] * cd * (1 - w[s]));
        for (let k = 0; k < 3; k++) Ftot[k] += Dp[k] + Fpost[s][k];
        const m1 = cross(sub(this.stripPt[s], cg), Dp), m2 = cross(sub(this.stripCen[s], cg), Fpost[s]);
        for (let k = 0; k < 3; k++) M[k] += m1[k] + m2[k];
      }
      const Vb = Math.hypot(ux, uz);
      if (Vb > 1e-6) {
        const reL = Math.max(Vb * this.body.length_m / NU, 1e3);
        const cf = reL < 5e5 ? 1.328 / Math.sqrt(reL) : 0.074 / reL ** 0.2;
        const Db = mul([ux, 0, uz], 0.5 * RHO * Vb * (cf * this.body.wet_m2 + this.body.cdA_form));
        for (let k = 0; k < 3; k++) Ftot[k] += Db[k];
        const m = cross(this.bodyArm, Db); for (let k = 0; k < 3; k++) M[k] += m[k];
      }
      return { F: Ftot, M, cl, w };
    }
  }

  // ===================================================================
  //  組立機体
  // ===================================================================
  const bodyCache = new Map();

  class Glider {
    constructor(params, opts = {}) {
      const P = this.P = Object.assign({}, DEFAULTS, params);
      const geo = this.geo = new Geom(P);
      // 胴体のボクセル化は重いので、胴体に関係する値が同じならキャッシュを使う
      const key = JSON.stringify(Object.keys(P).filter((k) => !/^(RUBBER|PULL|LAUNCH|STATIC|BALLAST_MASS|BALLAST_DENSITY|WING_T$|WING_CAMBER|WING_SPAN|WING_DIHEDRAL|WING_RIB|WING_TIP|HT_SPAN|HT_TIP)/.test(k)).map((k) => P[k]));
      let bm = bodyCache.get(key);
      if (!bm) { bm = bodyMass(P, geo); bodyCache.set(key, bm); if (bodyCache.size > 20) bodyCache.delete(bodyCache.keys().next().value); }
      this.parts = { body: bm.item, wing: wingMass(P, geo), h_tail: tailMass(P, geo) };
      this.sideArea = bm.sideArea;
      const c = P.WING_CHORD, b = P.WING_SPAN;
      let S = 0, S2 = 0; const n = 2001, dy = b / (n - 1);
      for (let i = 0; i < n; i++) {
        const y = -b / 2 + i * dy, ch = c - Geom.planformLE(y, b, P.WING_TIP_R), wt = (i === 0 || i === n - 1) ? 0.5 : 1;
        S += ch * dy * wt; S2 += ch * ch * dy * wt;
      }
      this.S = S * 1e-6; this.MAC = S2 / S * 1e-3; this.b = b * 1e-3;
      const [wingPolar, wingClmax] = makeCamberedPlatePolar(P.WING_CAMBER);
      this.surfaces = [
        { name: 'wing', grid: wingGrid(P, geo), clmax: wingClmax, polar: wingPolar },
        { name: 'h_tail', grid: tailGrid(P, geo), clmax: 0.75, polar: polarFlatPlate },
      ];
      const items = Object.values(this.parts);
      this.structMass = items.reduce((a, p) => a + p.mass, 0);
      const stcg = [0, 1, 2].map((k) => items.reduce((a, p) => a + p.cg[k] * p.mass, 0) / this.structMass);
      this.aero = new Aero(this.surfaces, mul(stcg, 1e-3), {
        length_m: P.BODY_LEN * 1e-3, wet_m2: 2 * this.sideArea * 1e-6,
        cdA_form: P.BODY_T * (2 * P.NOSE_R + P.HOOK_DROP) * 1e-6, center_m: mul(this.parts.body.cg, 1e-3),
      });
      this.ballastPos = [P.NOSE_CX, 0, P.NOSE_CZ];
      this.npX = this.neutralPoint();
      this.ballastCapacity = Math.PI * (P.BALLAST_D / 2) ** 2 * P.BODY_T * 1e-3 * P.BALLAST_DENSITY;
      let bal = opts.ballast !== undefined ? opts.ballast : P.BALLAST_MASS;
      this.ballastAuto = bal === null || bal === undefined;
      if (this.ballastAuto) bal = this.ballastForMargin(P.STATIC_MARGIN);
      this.setBallast(bal);
    }
    setBallast(g) {
      this.ballast = g;
      const items = Object.values(this.parts), m = this.structMass + g;
      const cg = [0, 1, 2].map((k) => (items.reduce((a, p) => a + p.cg[k] * p.mass, 0) + this.ballastPos[k] * g) / m);
      let iyy = items.reduce((a, p) => a + p.iyyAbout(cg), 0);
      iyy += g * ((this.ballastPos[0] - cg[0]) ** 2 + (this.ballastPos[2] - cg[2]) ** 2);
      this.mass = m * 1e-3; this.cgMM = cg; this.iyy = iyy * 1e-9;
      this.aero.setCG(mul(cg, 1e-3));
      this.staticMargin = (this.npX - cg[0] * 1e-3) / this.MAC;
    }
    ballastForMargin(sm) {
      const xt = this.npX * 1e3 - sm * this.MAC * 1e3, items = Object.values(this.parts), m0 = this.structMass;
      const x0 = items.reduce((a, p) => a + p.cg[0] * p.mass, 0) / m0, xb = this.ballastPos[0];
      return Math.max(0, m0 * (x0 - xt) / (xt - xb));
    }
    coeffs(alphaDeg, V = 10) {
      const a = rad(alphaDeg), { F, M } = this.aero.force(V * Math.cos(a), V * Math.sin(a), 0);
      const qS = 0.5 * RHO * V * V * this.S;
      return [(-Math.sin(a) * F[0] + Math.cos(a) * F[2]) / qS, (Math.cos(a) * F[0] + Math.sin(a) * F[2]) / qS, M[1] / (qS * this.MAC)];
    }
    neutralPoint() {
      const V = 10, out = [];
      for (const a of [rad(1), rad(3)]) {
        const { F, M } = this.aero.force(V * Math.cos(a), V * Math.sin(a), 0), qS = 0.5 * RHO * V * V * this.S;
        out.push([(-Math.sin(a) * F[0] + Math.cos(a) * F[2]) / qS, M[1] / (qS * this.MAC)]);
      }
      return this.aero.cg[0] - this.MAC * (out[1][1] - out[0][1]) / (out[1][0] - out[0][0]);
    }
    trim(V = 8) {
      const bisect = (lo, hi, f, it) => {
        let flo = f(lo);
        for (let i = 0; i < it; i++) { const mid = 0.5 * (lo + hi), fm = f(mid); if (fm * flo > 0) { lo = mid; flo = fm; } else hi = mid; }
        return 0.5 * (lo + hi);
      };
      let f = (a) => this.coeffs(a, V)[2];
      if (f(-6) * f(16) > 0) return null;
      let a = bisect(-6, 16, f, 50);
      const W = this.mass * G;
      for (let k = 0; k < 8; k++) {
        const [CL, CD] = this.coeffs(a, V);
        if (CL < 0.05) return { alpha: a, CL, CD, LD: NaN, V: NaN, sink: NaN, gamma: NaN };
        const gam = Math.atan2(CD, CL);
        V = Math.sqrt(2 * W * Math.cos(gam) / (RHO * this.S * Math.max(CL, 1e-3)));
        f = (aa) => this.coeffs(aa, V)[2];
        a = bisect(a - 4, a + 4, f, 40);
      }
      const [CL, CD] = this.coeffs(a, V);
      return { alpha: a, CL, CD, LD: CL / CD, V, sink: V * Math.sin(Math.atan2(CD, CL)), gamma: deg(Math.atan2(CD, CL)) };
    }
    hookPointMM() {
      const P = this.P, hx1 = P.HOOK_X + P.HOOK_LEN / 2;
      return [hx1 - P.HOOK_NOTCH_DEPTH, 0, this.geo.boomBottom(hx1) - P.HOOK_NOTCH_Z];
    }
  }

  // ===================================================================
  //  ゴム発射 → 滑空
  // ===================================================================
  class Rubber {
    constructor(P) {
      this.L0 = derived(P).RUBBER_L0 * 1e-3;
      this.nA = P.RUBBER_STRANDS * P.RUBBER_WIDTH * P.RUBBER_THICK * 1e-6;
      this.mu = P.RUBBER_E_MPA * 1e6 / 3; this.eta = P.RUBBER_EFFICIENCY;
      this.mass = P.RUBBER_STRANDS * this.L0 * P.RUBBER_WIDTH * P.RUBBER_THICK * 1e-6 * P.RUBBER_DENSITY * 1e3;
    }
    force(L) { const l = L / this.L0; return l <= 1 ? 0 : this.nA * this.mu * (l - 1 / (l * l)) * this.eta; }
    energy(L) { const l = L / this.L0, e = (v) => v * v / 2 + 1 / v; return this.nA * this.mu * this.L0 * (e(l) - e(1)); }
  }
  const b2w = (bx, bz, th) => { const c = Math.cos(th), s = Math.sin(th); return [-bx * c - bz * s, -bx * s + bz * c]; };
  const w2b = (X, H, th) => { const c = Math.cos(th), s = Math.sin(th); return [-(X * c + H * s), -X * s + H * c]; };

  function simulate(gl, opt = {}) {
    const P = gl.P, tEnd = opt.tEnd || 40, dtL = opt.dtLaunch || 5e-5, dt = opt.dt || 5e-4;
    const pull = P.PULL * 1e-3, ang = rad(P.LAUNCH_ANGLE_DEG), rub = new Rubber(P);
    const cgb = mul(gl.cgMM, 1e-3), hookb = sub(mul(gl.hookPointMM(), 1e-3), cgb);
    const m = gl.mass, I = gl.iyy, aero = gl.aero;
    const probes = [sub(mul([P.NOSE_CX - P.NOSE_R, 0, P.NOSE_CZ], 1e-3), cgb), add(hookb, [0, 0, -0.003]),
      sub(mul([P.BODY_LEN, 0, gl.geo.boomBottom(P.BODY_LEN)], 1e-3), cgb)];
    const Lr = rub.L0 + pull, anchor = [0, P.LAUNCH_HEIGHT * 1e-3];
    const [hX, hH] = b2w(hookb[0], hookb[2], ang);
    const hook0 = [anchor[0] - Lr * Math.cos(ang), anchor[1] - Lr * Math.sin(ang)];
    let s = [hook0[0] - hX, hook0[1] - hH, ang, 0, 0, 0];
    const Est = rub.energy(Lr), mL = m + rub.mass / 3;
    let attached = true;
    const deriv = (st, on) => {
      const [X, H, th, VX, VH, q] = st, [bx, bz] = w2b(VX, VH, th);
      const { F, M } = aero.force(-bx, -bz, q);
      let [FX, FH] = b2w(F[0], F[2], th), My = M[1], mm = m;
      if (on) {
        const [rX, rH] = b2w(hookb[0], hookb[2], th), dx = anchor[0] - X - rX, dy = anchor[1] - H - rH, L = Math.hypot(dx, dy);
        const f = rub.force(L);
        if (f > 0) { FX += f * dx / L; FH += f * dy / L; My += rX * f * dy / L - rH * f * dx / L; }
        mm = mL;
      }
      FH -= m * G;
      return [VX, VH, q, FX / mm, FH / mm, My / I];
    };
    const rk4 = (st, h, on) => {
      const k1 = deriv(st, on), k2 = deriv(st.map((v, i) => v + h / 2 * k1[i]), on);
      const k3 = deriv(st.map((v, i) => v + h / 2 * k2[i]), on), k4 = deriv(st.map((v, i) => v + h * k3[i]), on);
      return st.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    };
    const rubberLen = (st) => { const [rX, rH] = b2w(hookb[0], hookb[2], st[2]); return Math.hypot(anchor[0] - st[0] - rX, anchor[1] - st[1] - rH); };
    const rec = { t: [], X: [], H: [], theta: [], V: [], alpha: [], gamma: [], q: [], rubber: [] };
    const record = (st, t) => {
      const [X, H, th, VX, VH, q] = st, [bx, bz] = w2b(VX, VH, th), V = Math.hypot(VX, VH);
      rec.t.push(t); rec.X.push(X); rec.H.push(H); rec.theta.push(deg(th)); rec.V.push(V);
      rec.alpha.push(V > 0.05 ? deg(Math.atan2(-bz, -bx)) : 0); rec.gamma.push(V > 0.05 ? deg(Math.atan2(VH, VX)) : 0);
      rec.q.push(deg(q)); rec.rubber.push(attached ? 1 : 0);
    };
    let t = 0, tRel = null, vRel = null;
    record(s, t);
    while (t < tEnd) {
      const on = attached, h = on ? dtL : dt;
      s = rk4(s, h, on); t += h;
      if (on && rubberLen(s) <= rub.L0) { attached = false; tRel = t; vRel = Math.hypot(s[3], s[4]); }
      if (on || t - rec.t[rec.t.length - 1] >= 2e-3 - 1e-9) if (!on || Math.round(t / h) % 10 === 0) record(s, t);
      const lowest = Math.min(...probes.map((p) => s[1] + b2w(p[0], p[2], s[2])[1]));
      if (lowest <= 0 && t > 0.05) { record(s, t); break; }
      if (Math.abs(s[2]) > 50) break;
    }
    const n = rec.t.length, interp = (x, xs, ys) => { let i = 1; while (i < xs.length - 1 && xs[i] < x) i++; const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1] || 1); return ys[i - 1] + f * (ys[i] - ys[i - 1]); };
    const summary = {
      mass_g: m * 1e3, rubber_energy_J: Est, rubber_energy_returned_J: Est * rub.eta, t_release: tRel, v_release: vRel,
      KE_release_J: vRel ? 0.5 * m * vRel * vRel : 0, flight_time: rec.t[n - 1], distance: rec.X[n - 1] - rec.X[0],
      max_height: Math.max(...rec.H), launch_height: rec.H[0], max_speed: Math.max(...rec.V),
      loops: Math.floor(Math.abs(rec.theta[n - 1] - rec.theta[0]) / 360),
      theta_release: tRel ? interp(tRel, rec.t, rec.theta) : null,
    };
    const after = []; for (let i = 0; i < n; i++) if (rec.t[i] > (tRel || 0) + 0.05) after.push(i);
    if (after.length) {
      summary.alpha_max = Math.max(...after.map((i) => Math.abs(rec.alpha[i])));
      summary.v_min = Math.min(...after.map((i) => rec.V[i]));
      summary.gamma_max = Math.max(...after.map((i) => rec.gamma[i]));
      const tail = after.slice(Math.floor(2 * after.length / 3));
      if (tail.length > 2) { const a = tail[0], b = tail[tail.length - 1]; if (rec.t[b] > rec.t[a]) summary.sink_end = -(rec.H[b] - rec.H[a]) / (rec.t[b] - rec.t[a]); }
    }
    rec.summary = summary;
    return rec;
  }

  // トリム CL が target になる尾翼取付角(二分法)
  function tuneTail(params, target = 0.45, iters = 14) {
    let lo = -6, hi = 6;
    for (let k = 0; k < iters; k++) {
      const mid = (lo + hi) / 2, g = new Glider(Object.assign({}, params, { HT_INCIDENCE_DEG: mid }));
      const t = g.trim();
      const cl = t ? t.CL : (g.coeffs(5)[2] > 0 ? 9 : -9);
      if (cl > target) lo = mid; else hi = mid;
    }
    return (lo + hi) / 2;
  }

  const api = { DEFAULTS, derived, Geom, Glider, simulate, tuneTail, RHO, G, _pyRound: pyRound };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.GliderEngine = api;
})(typeof self !== 'undefined' ? self : this);
