/* Moteur de calcul de la torsade : portage de torsade.py.
   Mêmes équations des télégraphistes généralisées, résolues autrement :
   avec V et J = j·η0·I toutes les matrices sont réelles. Chaque tranche est décrite
   par sa matrice admittance (J0,JL) = Y·(V0,VL), et les tranches sont assemblées par
   dédoublement, ce qui reste stable malgré les modes évanescents. */
function moteur() {
  const C0 = 299792458, MU0 = 4e-7 * Math.PI, ETA0 = MU0 * C0, PI = Math.PI;
  const zeros = n => new Float64Array(n);
  function mul(A, B, n, m = n) {                       // A(n×n)·B(n×m)
    const R = zeros(n * m);
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
      const a = A[i * n + k];
      if (a) for (let j = 0, r = i * m, b = k * m; j < m; j++) R[r + j] += a * B[b + j];
    }
    return R;
  }
  function solve(A, B, n, m) {                         // pivot partiel ; renvoie A⁻¹B
    A = A.slice(); B = B.slice();
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let i = c + 1; i < n; i++) if (Math.abs(A[i * n + c]) > Math.abs(A[p * n + c])) p = i;
      if (p !== c) {
        for (let j = c; j < n; j++) { const t = A[c * n + j]; A[c * n + j] = A[p * n + j]; A[p * n + j] = t; }
        for (let j = 0; j < m; j++) { const t = B[c * m + j]; B[c * m + j] = B[p * m + j]; B[p * m + j] = t; }
      }
      const d = 1 / A[c * n + c];
      for (let i = c + 1; i < n; i++) {
        const f = A[i * n + c] * d;
        if (!f) continue;
        for (let j = c + 1; j < n; j++) A[i * n + j] -= f * A[c * n + j];
        for (let j = 0; j < m; j++) B[i * m + j] -= f * B[c * m + j];
      }
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let k = i + 1; k < n; k++) {
        const f = A[i * n + k];
        if (f) for (let j = 0; j < m; j++) B[i * m + j] -= f * B[k * m + j];
      }
      const d = 1 / A[i * n + i];
      for (let j = 0; j < m; j++) B[i * m + j] *= d;
    }
    return B;
  }
  function gauss(n) {                                  // Gauss-Legendre sur [-1, 1]
    const x = zeros(n), w = zeros(n);
    for (let i = 0; i < n; i++) {
      let t = Math.cos(PI * (i + .75) / (n + .5)), d = 1;
      for (let k = 0; k < 60; k++) {
        let p0 = 1, p1 = t;
        for (let j = 2; j <= n; j++) [p0, p1] = [p1, ((2 * j - 1) * t * p1 - (j - 1) * p0) / j];
        d = n * (t * p1 - p0) / (t * t - 1);
        const s = p1 / d; t -= s;
        if (Math.abs(s) < 1e-15) break;
      }
      x[i] = t; w[i] = 2 / ((1 - t * t) * d * d);
    }
    return [x, w];
  }
  const coupure = (m, n, a, b) => C0 / 2 * Math.hypot(m / a, n / b);
  function guide(f, a, b) {
    const fc = C0 / 2 / a, k0 = 2 * PI * f / C0, beta = k0 * Math.sqrt(1 - (fc / f) ** 2);
    return { fc, k0, beta, lg: 2 * PI / beta, Z: ETA0 * k0 / beta };
  }
  function attenuation(f, a, b, sigma) {
    const rs = Math.sqrt(PI * f * MU0 / sigma), { k0, beta } = guide(f, a, b);
    return rs / (a ** 3 * b * beta * k0 * ETA0) * (2 * b * PI ** 2 + a ** 3 * k0 ** 2);
  }
  /* Champ modal normalisé [e_u, e_v, div, rot] au point (u, v), origine au centre */
  function champ(q, u, v, a, b) {
    const kx = q.m * PI / a, ky = q.n * PI / b, x = u + a / 2, y = v + b / 2;
    const cx = Math.cos(kx * x), sx = Math.sin(kx * x), cy = Math.cos(ky * y), sy = Math.sin(ky * y);
    const N = Math.sqrt((q.m ? 2 : 1) * (q.n ? 2 : 1) / (a * b)) / q.kc;
    return q.te ? [-N * ky * cx * sy, N * kx * sx * cy, 0, N * q.kc ** 2 * cx * cy]
      : [-N * kx * cx * sy, -N * ky * sx * cy, N * q.kc ** 2 * sx * sy, 0];
  }
  const memo = new Map();
  function base(a, b, nb) {
    const cle = [a, b, nb].join();
    if (memo.has(cle)) return memo.get(cle);
    let L = [];
    for (let m = 0; m < 40; m++) for (let n = 0; n < 40; n++) {
      if ((m + n) % 2 === 0) continue;                 // symétrie de rotation de 180°
      const kc = PI * Math.hypot(m / a, n / b);
      L.push({ te: true, m, n, kc, nom: `TE${m}${n}` });
      if (m && n) L.push({ te: false, m, n, kc, nom: `TM${m}${n}` });
    }
    L.sort((p, q) => Math.abs(p.kc - q.kc) > 1e-6 ? p.kc - q.kc : (q.te ? 1 : 0) - (p.te ? 1 : 0));
    L = L.slice(0, nb);
    const ng = 24 + 2 * Math.max(...L.map(q => Math.max(q.m, q.n))), [t, w] = gauss(ng);
    const C = zeros(nb * nb), F = L.map(() => 0);
    for (let i = 0; i < ng; i++) for (let j = 0; j < ng; j++) {
      const u = t[i] * a / 2, v = t[j] * b / 2, W = w[i] * w[j] * a * b / 4;
      L.forEach((q, k) => { const c = champ(q, u, v, a, b); F[k] = [v * c[0] - u * c[1], u * c[0] + v * c[1], c[2], c[3]]; });
      for (let m = 0; m < nb; m++) for (let n = 0; n < nb; n++)
        C[m * nb + n] += W * (F[m][2] * F[n][0] - F[m][1] * F[n][3]);
    }
    const mx = Math.max(...C.map(Math.abs));
    for (let i = 0; i < C.length; i++) if (Math.abs(C[i]) < 1e-9 * mx) C[i] = 0;
    const r = { modes: L, C, nb };
    memo.set(cle, r);
    if (memo.size > 30) memo.delete(memo.keys().next().value);
    return r;
  }
  /* Loi de torsion : fraction de l'angle total à l'abscisse réduite s */
  function loi(s, type, r) {
    s = Math.min(1, Math.max(0, s));
    if (type === 'cosinus') return s - Math.sin(2 * PI * s) / (2 * PI);
    if (type === 'trapeze') {
      const h = 1 / (1 - r);
      return s < r ? h * s * s / (2 * r) : s > 1 - r ? 1 - h * (1 - s) ** 2 / (2 * r) : h * (s - r / 2);
    }
    return s;
  }
  const crete = (type, r) => type === 'cosinus' ? 2 : type === 'trapeze' ? 1 / (1 - r) : 1;

  /* Tranche élémentaire de taux p et d'épaisseur h (série de Taylor de l'exponentielle) */
  function feuille(B, A, D, s, p, h) {
    const n = B.nb, N = 2 * n, M = zeros(N * N);
    for (let i = 0; i < n; i++) {
      M[i * N + n + i] = -A[i] * h; M[(n + i) * N + i] = -D[i] * h;
      for (let j = 0; j < n; j++) {
        M[i * N + j] = p * h * B.C[i * n + j] * s[j] / s[i];
        M[(n + i) * N + n + j] = -p * h * B.C[j * n + i] * s[i] / s[j];
      }
    }
    let P = zeros(N * N), T = zeros(N * N);
    for (let i = 0; i < N; i++) P[i * N + i] = T[i * N + i] = 1;
    for (let k = 1; k <= 9; k++) {
      T = mul(M, T, N);
      for (let i = 0; i < T.length; i++) { T[i] /= k; P[i] += T[i]; }
    }
    const bl = (r, c) => { const R = zeros(n * n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) R[i * n + j] = P[(r * n + i) * N + c * n + j]; return R; };
    const I = zeros(n * n); for (let i = 0; i < n; i++) I[i * n + i] = 1;
    const inv = solve(bl(0, 1), I, n, n), y11 = mul(inv, bl(0, 0), n), P22 = bl(1, 1);
    for (let i = 0; i < y11.length; i++) y11[i] = -y11[i];
    const y22 = mul(P22, inv, n), y21 = mul(P22, y11, n), P21 = bl(1, 0);
    for (let i = 0; i < y21.length; i++) y21[i] += P21[i];
    return { a: y11, b: inv, c: y21, d: y22 };
  }
  /* Assemble deux tronçons ; Q1, Q2 donnent V au milieu */
  function joindre(g, d, n) {
    const K = zeros(n * n), R = zeros(2 * n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      K[i * n + j] = g.d[i * n + j] - d.a[i * n + j];
      R[i * 2 * n + j] = -g.c[i * n + j]; R[i * 2 * n + n + j] = d.b[i * n + j];
    }
    const Q = solve(K, R, n, 2 * n), H = mul(g.b, Q, n, 2 * n), B = mul(d.c, Q, n, 2 * n);
    const o = { a: g.a.slice(), b: zeros(n * n), c: zeros(n * n), d: d.d.slice(), Q, g, dr: d };
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const k = i * n + j, l = i * 2 * n + j;
      o.a[k] += H[l]; o.b[k] = H[l + n]; o.c[k] = B[l]; o.d[k] += B[l + n];
    }
    return o;
  }
  /* Résout la torsade o = {a, b, L, th, type, r, nb, sigma} à la fréquence f */
  function resoudre(o, f, details) {
    const nb = o.nb || 48, B = base(o.a, o.b, nb), n = nb, k0 = 2 * PI * f / C0;
    const A = zeros(n), D = zeros(n), s = zeros(n), jy = zeros(n), gam = zeros(n);
    B.modes.forEach((q, i) => {
      const g2 = q.kc ** 2 - k0 ** 2, g = Math.sqrt(Math.abs(g2));
      gam[i] = g;
      const z = q.te ? k0 / g : g / k0;                // échelle ≈ |impédance| / η0
      s[i] = Math.sqrt(z);
      // dV/dz = -A·J, dJ/dz = -D·V avec J = jη0·I, V = s·V', J = J'/s
      A[i] = (q.te ? k0 : -g2 / k0) / z;
      D[i] = (q.te ? g2 / k0 : -k0) * z;
      // J' = ±(jη0·Y0)·V' ; mode évanescent : jη0·Y0 réel
      jy[i] = (q.te ? g / k0 : -k0 / g) * z;
    });
    const type = o.th ? o.type || 'uniforme' : 'uniforme', gm = Math.max(...gam);
    const ns = type === 'uniforme' ? 1 : 32, H = o.L / ns, cache = new Map(), feuilles = [];
    const plancher = details && ns === 1 ? 6 : 0;      // points intérieurs pour le champ
    for (let i = 0; i < ns; i++) {
      const p = o.th * (loi((i + 1) / ns, type, o.r) - loi(i / ns, type, o.r)) / H, cle = p.toFixed(6);
      if (!cache.has(cle)) {
        const k = Math.max(plancher, Math.ceil(Math.log2((gm + Math.abs(p) * 2) * H / .5)), 0);
        let t = feuille(B, A, D, s, p, H / 2 ** k);
        for (let j = 0; j < k; j++) t = joindre(t, t, n);
        cache.set(cle, t);
      }
      feuilles.push(cache.get(cle));
    }
    let niv = feuilles;
    while (niv.length > 1) { const x = []; for (let i = 0; i < niv.length; i += 2) x.push(joindre(niv[i], niv[i + 1], n)); niv = x; }
    const Y = niv[0], m = n - 1, E = zeros(4 * m * m), R = zeros(4 * m);
    // élimine les modes évanescents, terminés par leur impédance caractéristique
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const k = (i + 1) * n + j + 1;
        E[i * 2 * m + j] = Y.a[k]; E[i * 2 * m + m + j] = Y.b[k];
        E[(m + i) * 2 * m + j] = Y.c[k]; E[(m + i) * 2 * m + m + j] = Y.d[k];
      }
      E[i * 2 * m + i] += jy[i + 1] * -1 * -1;         // J0 = -jy·V0
      E[(m + i) * 2 * m + m + i] -= jy[i + 1];         // JL = +jy·VL
      const k = (i + 1) * n;
      R[2 * i] = -Y.a[k]; R[2 * i + 1] = -Y.b[k]; R[2 * (m + i)] = -Y.c[k]; R[2 * (m + i) + 1] = -Y.d[k];
    }
    const X = solve(E, R, 2 * m, 2), y = [Y.a[0], Y.b[0], Y.c[0], Y.d[0]];
    for (let j = 0; j < m; j++) for (let c = 0; c < 2; c++) {
      y[c] += Y.a[j + 1] * X[2 * j + c] + Y.b[j + 1] * X[2 * (m + j) + c];
      y[2 + c] += Y.c[j + 1] * X[2 * j + c] + Y.d[j + 1] * X[2 * (m + j) + c];
    }
    // TE10 : J0 = j(1-b), JL = j·t, V0 = 1+b, VL = t (échelle normalisée)
    // y11(1+b) + y12·t = j(1-b) ;  y21(1+b) + y22·t = j·t
    const cx = (r, i) => ({ r, i }), cm = (p, q) => cx(p.r * q.r - p.i * q.i, p.r * q.i + p.i * q.r);
    const cd = (p, q) => { const d = q.r ** 2 + q.i ** 2; return cx((p.r * q.r + p.i * q.i) / d, (p.i * q.r - p.r * q.i) / d); };
    const de = cm(cx(y[0], 1), cx(y[3], -1)); de.r -= y[1] * y[2];
    const w = cd(cx(0, 2), de);                        // V0 = 2j·(y22-j)/dét
    const v0 = cm(w, cx(y[3], -1)), t = cm(w, cx(-y[2], 0));
    let s11 = cx(v0.r - 1, v0.i), s21 = t;
    const res = { s11, s21 };
    if (o.sigma) {
      const e = Math.exp(-attenuation(f, o.a, o.b, o.sigma) * o.L);
      res.s11 = cx(s11.r * e, s11.i * e); res.s21 = cx(s21.r * e, s21.i * e);
    }
    if (details) {                                     // V(z) aux points intérieurs
      const vec = p => { const a = zeros(n), b = zeros(n); a[0] = v0[p]; b[0] = t[p];
        for (let j = 0; j < m; j++) { a[j + 1] = X[2 * j] * v0[p] + X[2 * j + 1] * t[p]; b[j + 1] = X[2 * (m + j)] * v0[p] + X[2 * (m + j) + 1] * t[p]; }
        return [a, b]; };
      const [ar, br] = vec('r'), [ai, bi] = vec('i'), pts = [];
      const demi = (T, a, b) => { const v = zeros(n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) v[i] += T.Q[i * 2 * n + j] * a[j] + T.Q[i * 2 * n + n + j] * b[j]; return v; };
      const desc = (T, z0, z1, Ar, Ai, Br, Bi, prof) => {
        if (!prof || !T.Q) return;
        const Mr = demi(T, Ar, Br), Mi = demi(T, Ai, Bi), zm = (z0 + z1) / 2;
        desc(T.g, z0, zm, Ar, Ai, Mr, Mi, prof - 1); pts.push([zm, Mr, Mi]); desc(T.dr, zm, z1, Mr, Mi, Br, Bi, prof - 1);
      };
      desc(Y, 0, o.L, ar, ai, br, bi, 6);
      const ech = v => v.map((x, i) => x * s[i] / s[0]);
      const acces = details.acces, out = [], NA = 16, be = gam[0];
      for (let i = NA; i > 0; i--) {
        const z = -acces * i / NA, c = Math.cos(be * z), S = Math.sin(be * z);
        const vr = ar.map((x, k) => x * Math.exp(gam[k] * z)), vi = ai.map((x, k) => x * Math.exp(gam[k] * z));
        vr[0] = c + s11.r * c - s11.i * S; vi[0] = -S + s11.r * S + s11.i * c;
        out.push([z, vr, vi]);
      }
      out.push([0, ar, ai], ...pts, [o.L, br, bi]);
      for (let i = 1; i <= NA; i++) {
        const d = acces * i / NA, c = Math.cos(be * d), S = Math.sin(be * d);
        const vr = br.map((x, k) => x * Math.exp(-gam[k] * d)), vi = bi.map((x, k) => x * Math.exp(-gam[k] * d));
        vr[0] = t.r * c + t.i * S; vi[0] = t.i * c - t.r * S;
        out.push([o.L + d, vr, vi]);
      }
      res.modes = B.modes;
      res.champ = out.map(([z, r, i]) => ({ z, phi: o.th * loi(z / o.L, type, o.r), r: ech(r), i: ech(i) }));
    }
    return res;
  }
  const dB = c => 20 * Math.log10(Math.max(Math.hypot(c.r, c.i), 1e-12));
  const pente = (a, b, p) => Math.atan(Math.abs(p) * Math.hypot(a, b) / 2);
  const lin = (x, y, n) => Array.from({ length: n }, (_, i) => n < 2 ? x : x + (y - x) * i / (n - 1));
  const pire = (o, fs) => Math.max(...fs.map(f => dB(resoudre(o, f).s11)));

  /* Plus courte longueur respectant l'objectif : balayage puis dichotomie */
  function optimiser(o, q) {
    const fs = q.f2 > q.f1 ? lin(q.f1, q.f2, 9) : [q.f1], Ls = lin(q.L1, q.L2, Math.round((q.L2 - q.L1) / 1e-3) + 1);
    const vite = { ...o, nb: 20, sigma: null }, fin = { ...o, nb: o.type === 'uniforme' ? 48 : 30, sigma: null };
    const okL = L => pente(o.a, o.b, crete(o.type, o.r) * o.th / L) <= q.pente;
    const crit = Ls.map(L => pire({ ...vite, L }, fs));
    const bon = L => okL(L) && pire({ ...fin, L }, fs) <= q.cible;
    let sol = null;
    for (let i = 0; i < Ls.length && sol === null; i++) {
      if (!okL(Ls[i]) || crit[i] > q.cible + 1.5 || !bon(Ls[i])) continue;
      let hi = Ls[i], lo = i ? Ls[i - 1] : hi;
      if (i) for (let k = 0; k < 6; k++) { const m = (lo + hi) / 2; if (bon(m)) hi = m; else lo = m; }
      sol = Math.ceil(hi * 1e4 - 1e-6) / 1e4;
    }
    return { sol, Ls, crit };
  }
  return { C0, ETA0, coupure, guide, attenuation, champ, base, loi, crete, resoudre, dB, pente, lin, pire, optimiser };
}
if (typeof module !== 'undefined') module.exports = moteur;