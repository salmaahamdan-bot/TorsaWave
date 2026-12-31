"""Validation indépendante du modèle modal par éléments finis 3D (NGSolve).

La torsade est maillée dans sa géométrie cartésienne réelle (maillage droit
déformé, éléments courbes) : on n'utilise ni le repère tournant, ni la
matrice de couplage du modèle. Nécessite : pip install ngsolve

    python validation_fem.py                 # tous les cas → validation_fem.csv
    python validation_fem.py 50 90 10 U      # un cas : L (mm), angle (°), f (GHz),
                                             # profil U (uniforme) ou C (cosinus)
"""
import csv
import subprocess
import sys

import numpy as np

import torsade as tw

A, B = 22.86e-3, 10.16e-3
PROFIL = {"U": "Uniforme", "C": "Cosinus surélevé"}
CAS = [(20, 90, 10, "U"), (23, 90, 10, "U"), (30, 90, 10, "U"), (36, 90, 10, "U"),
       (43, 90, 10, "U"), (50, 90, 10, "U"), (43, 90, 8.2, "U"), (43, 90, 12.4, "U"),
       (30, 45, 10, "U"), (40, 90, 10, "C"), (50, 90, 10, "C")]


def fem(L, theta, f, type_="U", nx=5, ny=3, acces=25e-3, ordre=3):
    import ngsolve as ng
    from ngsolve.meshes import MakeStructured3DMesh

    # noeuds imposés aux jonctions (rupture de pente de φ)
    n1, n2 = max(4, round(acces / 5e-3)), max(5, int(np.ceil(L / 4.5e-3)))
    nz = 2 * n1 + n2
    zs = np.r_[np.linspace(-acces, 0, n1 + 1), np.linspace(0, L, n2 + 1)[1:],
               np.linspace(L, L + acces, n1 + 1)[1:]] * 1e3
    mesh = MakeStructured3DMesh(
        hexes=True, nx=nx, ny=ny, nz=nz,
        mapping=lambda x, y, z: ((x - .5) * A * 1e3, (y - .5) * B * 1e3, zs[int(round(z * nz))]))
    x, y, z = ng.x, ng.y, ng.z
    s = z / (L * 1e3)
    loi = s if type_ == "U" else s - ng.sin(2 * np.pi * s) / (2 * np.pi)
    phi = theta * ng.IfPos(z, ng.IfPos(z - L * 1e3, 1, loi), 0)
    dep = ng.GridFunction(ng.VectorH1(mesh, order=4))
    dep.Interpolate(ng.CF((x * ng.cos(phi) - y * ng.sin(phi) - x,
                           x * ng.sin(phi) + y * ng.cos(phi) - y, 0)))
    k0 = 2 * np.pi * f / tw.C0 * 1e-3            # rad/mm
    beta = np.sqrt(k0**2 - (np.pi / (A * 1e3)) ** 2)
    # frontières de MakeStructured3DMesh : back,left,front,right,bottom,top
    fes = ng.HCurl(mesh, order=ordre, complex=True, dirichlet="back|left|front|right")
    E, w = fes.TnT()
    mesh.SetDeformation(dep)
    # repérage dans les coordonnées déformées
    r = lambda t: (ng.CF((-np.sin(t), np.cos(t), 0)), x * np.cos(t) + y * np.sin(t))
    n0 = np.sqrt(2 / (A * B * 1e6))
    d1, u1 = r(0.0)
    d2, u2 = r(theta)
    m1 = n0 * ng.cos(np.pi * u1 / (A * 1e3)) * d1
    m2 = n0 * ng.cos(np.pi * u2 / (A * 1e3)) * d2
    a = ng.BilinearForm(fes, symmetric=True)
    a += (ng.curl(E) * ng.curl(w) - k0**2 * E * w) * ng.dx
    a += 1j * beta * E.Trace() * w.Trace() * ng.ds("bottom|top")
    rhs = ng.LinearForm(fes)
    rhs += 2j * beta * m1 * w.Trace() * ng.ds("bottom")
    a.Assemble(), rhs.Assemble()
    sol = ng.GridFunction(fes)
    sol.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * rhs.vec
    s11 = ng.Integrate(sol * m1, mesh, ng.BND, definedon=mesh.Boundaries("bottom")) - 1
    s21 = ng.Integrate(sol * m2, mesh, ng.BND, definedon=mesh.Boundaries("top"))
    dephase = np.exp(2j * beta * acces * 1e3)
    # rapport |E_u/E_v| au centre de la torsade (repère tournant, φ = θ/2)
    ex, ey, _ = sol(mesh(0, 0, L * 5e2))
    c, s_ = np.cos(theta / 2), np.sin(theta / 2)
    ratio = abs(c * ex + s_ * ey) / abs(-s_ * ex + c * ey)
    return s11 * dephase, s21 * dephase, ratio, fes.ndof


def un_cas(L_mm, th_deg, f_ghz, type_="U", **kw):
    L, th, f = L_mm * 1e-3, np.radians(th_deg), f_ghz * 1e9
    s11, s21, ratio, ndof = fem(L, th, f, type_, **kw)
    t = tw.Torsade(A, B, L, th, PROFIL[type_], nb_modes=80)
    m11, m21 = t.S(f)
    eu, ev = t.champ(t.amplitudes(f, L / 2)[:, 0], 0.0, 0.0)
    ph = lambda s: float(np.degrees(np.angle(s)))
    return [L_mm, th_deg, f_ghz, type_, round(float(tw.dB(m11)), 2), round(float(tw.dB(s11)), 2),
            round(ph(m21), 2), round(ph(s21), 2),
            round(float(abs(eu / ev)), 4), round(float(ratio), 4), f"{abs(s11)**2 + abs(s21)**2 - 1:.1e}", ndof]


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        kw = dict(zip(("nx", "ny"), map(int, sys.argv[5:7])))
        print(*un_cas(*map(float, sys.argv[1:4]), sys.argv[4] if len(sys.argv) > 4 else "U", **kw), sep=",")
        sys.exit()
    with open("validation_fem.csv", "w", newline="") as fic:
        w = csv.writer(fic)
        w.writerow(["L_mm", "angle_deg", "f_GHz", "profil", "S11_modal_dB", "S11_FEM_dB",
                    "arg_S21_modal_deg", "arg_S21_FEM_deg",
                    "EuEv_modal", "EuEv_FEM", "bilan_FEM", "inconnues"])
        # deux processus à la fois pour ne pas saturer la mémoire
        for i in range(0, len(CAS), 2):
            ps = [subprocess.Popen([sys.executable, __file__, *map(str, c)],
                                   stdout=subprocess.PIPE, text=True) for c in CAS[i:i + 2]]
            for p in ps:
                ligne = p.communicate()[0].strip().splitlines()[-1].split(",")
                w.writerow(ligne), print(ligne)