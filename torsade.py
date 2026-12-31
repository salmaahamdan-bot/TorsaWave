"""Modèle électromagnétique d'une torsade de guide rectangulaire.

Principe
--------
Dans le repère (u, v, z) qui tourne avec la section, le guide torsadé redevient
un guide DROIT. Les équations de Maxwell y gardent leur forme, au prix d'un
terme supplémentaire proportionnel au taux de torsion p = dφ/dz (rad/m).
On projette les champs transverses sur les modes TE/TM du guide droit :

    dV/dz = -Zs·I + p·C ·V          (équations des télégraphistes
    dI/dz = -Ys·V - p·Cᵀ·I           généralisées)

V, I : amplitudes modales ; C : matrice de couplage due à la torsion.
Aux jonctions guide droit / torsade, V et I sont continus : la matrice S
s'obtient donc par simple raccordement modal, sans approximation autre que
la troncature du nombre de modes.

Conventions : e^{+jωt}, unités SI, parois parfaitement conductrices, air.
Les pertes ohmiques sont ajoutées au premier ordre (méthode des perturbations).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C0**2)
ETA0 = MU0 * C0

# nom : (a mm, b mm, fmin GHz, fmax GHz) -- tableau du sujet
GUIDES = {
    "WR-137": (34.85, 15.80, 5.85, 8.2),
    "WR-112": (28.50, 12.62, 7.05, 10.0),
    "WR-90": (22.86, 10.16, 8.2, 12.4),
    "WR-75": (19.05, 9.525, 10.0, 15.0),
    "WR-62": (15.80, 7.90, 12.4, 18.0),
    "WR-42": (10.668, 4.318, 18.0, 26.5),
}


# --------------------------------------------------------------------------
# 1. Guide droit : grandeurs classiques
# --------------------------------------------------------------------------
def freq_coupure(m, n, a, b):
    """Fréquence de coupure (Hz) du mode TEmn ou TMmn."""
    return C0 / 2 * np.hypot(m / a, n / b)


def guide_droit(f, a, b):
    """Constante de phase, longueur d'onde guidée et impédance du TE10."""
    fc = C0 / (2 * a)
    k0 = 2 * np.pi * f / C0
    beta = k0 * np.sqrt(1 - (fc / f) ** 2)
    return dict(fc=fc, k0=k0, beta=beta, lambda_g=2 * np.pi / beta,
                Z=ETA0 * k0 / beta, v_phi=2 * np.pi * f / beta)


def attenuation_te10(f, a, b, sigma):
    """Affaiblissement ohmique du TE10 (Np/m), guide droit."""
    f = np.asarray(f, float)
    rs = np.sqrt(np.pi * f * MU0 / sigma)
    k0 = 2 * np.pi * f / C0
    beta = np.sqrt(k0**2 - (np.pi / a) ** 2)
    return rs / (a**3 * b * beta * k0 * ETA0) * (2 * b * np.pi**2 + a**3 * k0**2)


# --------------------------------------------------------------------------
# 2. Base modale et matrice de couplage
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Mode:
    type: str  # "TE" ou "TM"
    m: int
    n: int
    kc: float

    @property
    def nom(self):
        return f"{self.type}{self.m}{self.n}"


def liste_modes(a, b, nb):
    """Les `nb` modes de plus basse coupure couplés au TE10.

    La torsion conserve la symétrie de rotation de 180° autour de l'axe :
    seuls les modes tels que m + n est impair sont excités par le TE10.
    """
    modes = []
    for m in range(0, 40):
        for n in range(0, 40):
            if (m + n) % 2 == 0:
                continue
            kc = np.pi * np.hypot(m / a, n / b)
            modes.append(Mode("TE", m, n, kc))
            if m and n:
                modes.append(Mode("TM", m, n, kc))
    modes.sort(key=lambda q: (round(q.kc, 6), q.type))
    return modes[:nb]


def champ_modal(mode, u, v, a, b):
    """Champ électrique transverse normalisé (∫|e|² dS = 1), sa divergence
    et la composante z de son rotationnel. Origine au centre du guide."""
    kx, ky = mode.m * np.pi / a, mode.n * np.pi / b
    x, y = u + a / 2, v + b / 2
    cx, sx, cy, sy = np.cos(kx * x), np.sin(kx * x), np.cos(ky * y), np.sin(ky * y)
    norme = np.sqrt((1 if mode.m == 0 else 2) * (1 if mode.n == 0 else 2) / (a * b)) / mode.kc
    if mode.type == "TE":       # e = -z × grad(cos·cos)  → E_v > 0 pour TE10
        eu, ev = -ky * cx * sy, kx * sx * cy
        div, rot = 0 * cx, mode.kc**2 * cx * cy
    else:                       # e = -grad(sin·sin)
        eu, ev = -kx * cx * sy, -ky * sx * cy
        div, rot = mode.kc**2 * sx * sy, 0 * cx
    return norme * eu, norme * ev, norme * div, norme * rot


@lru_cache(maxsize=64)
def base(a, b, nb):
    """Modes et matrice de couplage C (par unité de taux de torsion)."""
    modes = liste_modes(a, b, nb)
    ng = 24 + 2 * max(max(q.m, q.n) for q in modes)
    t, w = np.polynomial.legendre.leggauss(ng)
    U, Vv = np.meshgrid(t * a / 2, t * b / 2, indexing="ij")
    W = np.outer(w, w).ravel() * a * b / 4
    F = np.array([champ_modal(q, U, Vv, a, b) for q in modes]).reshape(len(modes), 4, -1)
    eu, ev, div, rot = F.transpose(1, 0, 2)
    U, Vv = U.ravel(), Vv.ravel()
    A_e = Vv * eu - U * ev        # α·e  avec α = (v, -u)
    R_e = U * eu + Vv * ev        # (z×α)·e
    # C_mn = ∫ div(e_m) (α·e_n) - ∫ (z×α·e_m) rot(e_n)
    C = (div * W) @ A_e.T - (R_e * W) @ rot.T
    C[np.abs(C) < 1e-9 * np.abs(C).max()] = 0
    return tuple(modes), C


# --------------------------------------------------------------------------
# 3. Profils de torsion
# --------------------------------------------------------------------------
PROFILS = ("Uniforme", "Adouci (trapèze)", "Cosinus surélevé")


def profil(z, L, theta, type_="Uniforme", r=0.3):
    """Angle φ(z) et taux p(z) = dφ/dz. `r` : fraction de L de chaque rampe."""
    s = np.clip(np.asarray(z, float) / L, 0, 1)
    if type_ == "Uniforme" or (type_ == "Adouci (trapèze)" and r <= 0):
        return theta * s, np.full_like(s, theta / L)
    if type_ == "Cosinus surélevé":
        return (theta * (s - np.sin(2 * np.pi * s) / (2 * np.pi)),
                theta / L * (1 - np.cos(2 * np.pi * s)))
    r = min(r, 0.5)
    h = 1 / (1 - r)                       # valeur du plateau (aire = 1)
    p = h * np.minimum(1, np.minimum(s, 1 - s) / r)
    phi = np.where(s < r, h * s**2 / (2 * r),
                   np.where(s > 1 - r, 1 - h * (1 - s) ** 2 / (2 * r), h * (s - r / 2)))
    return theta * phi, theta / L * p


# --------------------------------------------------------------------------
# 4. Résolution : modes propres de la torsade et raccordement
# --------------------------------------------------------------------------
class Torsade:
    """Torsade reliant deux guides droits identiques.

    a, b, L en mètres ; theta en radians ; sigma = None pour des parois parfaites.
    """

    def __init__(self, a, b, L, theta, type_="Uniforme", r=0.3, nb_modes=48,
                 sigma=None, tranches=20):
        self.a, self.b, self.L, self.theta = a, b, L, theta
        self.type, self.r, self.sigma = type_, r, sigma
        self.modes, self.C = base(a, b, nb_modes)
        self.kc = np.array([q.kc for q in self.modes])
        self.te = np.array([q.type == "TE" for q in self.modes])
        # p → -p revient à changer le signe des modes « m pair »
        self.sg = np.array([1.0 if q.m % 2 else -1.0 for q in self.modes])[:, None]
        self.ns = 1 if type_ == "Uniforme" or theta == 0 else tranches
        self.bords = np.linspace(0, L, self.ns + 1)
        # taux moyen exact de chaque tranche : l'angle total est respecté
        phi = profil(self.bords, L, theta, type_, r)[0]
        self.p = np.diff(phi) / np.diff(self.bords)

    # --- grandeurs du guide droit ---------------------------------------
    def _droit(self, f):
        w = 2 * np.pi * f
        g2 = self.kc**2 - (w / C0) ** 2 + 0j
        g = np.sqrt(g2)
        g = np.where(g.real < 0, -g, g)
        g = np.where(np.abs(g.real) < 1e-12 * np.abs(g), 1j * np.abs(g.imag), g)
        zs = np.where(self.te, 1j * w * MU0, g2 / (1j * w * EPS0))
        ys = np.where(self.te, g2 / (1j * w * MU0), 1j * w * EPS0)
        return g, zs, ys, zs / g           # zs/g = impédance modale

    def modes_torsades(self, f, p):
        """Modes propres du guide torsadé : (γ, V, I) des ondes +z."""
        g, zs, ys, z0 = self._droit(f)
        if abs(p) < 1e-9:
            return g, np.eye(len(g)) + 0j, np.diag(1 / z0)
        # Variables V et j·η0·I : matrice réelle, mieux conditionnée
        n = len(g)
        M = np.block([[p * self.C, -np.diag(zs / (1j * ETA0))],
                      [-np.diag(ys * 1j * ETA0), -p * self.C.T]])
        val, vec = np.linalg.eig(M.real)
        V, I = vec[:n].astype(complex), vec[n:] / (1j * ETA0)
        puiss = np.real(np.sum(V * I.conj(), axis=0))
        prop = np.abs(val.real) < 1e-6 * np.abs(val).max()
        avant = np.where(prop, puiss > 0, val.real < 0)
        if avant.sum() != n:
            raise ArithmeticError("Séparation des modes avant/arrière impossible")
        gam = -val[avant]
        k = np.lexsort((np.abs(gam.imag), np.round(gam.real, 3)))
        return gam[k], V[:, avant][:, k], I[:, avant][:, k]

    def _systeme(self, f):
        """Résout le raccordement global pour une onde TE10 unité incidente.

        Dans chaque tranche : ondes montantes (réf. entrée) et descendantes
        (réf. sortie) → uniquement des exponentielles décroissantes.
        """
        g, _, _, z0 = self._droit(f)
        n, ns = len(g), self.ns
        tr, connus = [], {}
        for p, dz in zip(self.p, np.diff(self.bords)):
            cle = round(p, 6)              # profils symétriques : calcul unique
            if cle not in connus:
                connus[cle] = self.modes_torsades(f, p)
            gp, V, I = connus[cle]
            # onde retour : symétrie z → -z, donc p → -p et H → -H
            tr.append((gp, V, I, self.sg * V, -self.sg * I, np.exp(-gp * dz)))
        eye, y0 = np.eye(n), np.diag(1 / z0)
        N = 2 * n * (ns + 1)
        blocs, rhs = [], np.zeros(N, complex)

        def pose(l, c, m):
            blocs.append((l, c, m))

        # inconnues : [b_entrée, (c+_1, c-_1), …, b_sortie]
        for j in range(ns + 1):
            l, m = 2 * n * j, 2 * n * j + n    # lignes : continuité de V, de η0·I
            if j == 0:
                pose(l, 0, eye), pose(m, 0, -y0 * ETA0)
                rhs[l], rhs[m] = -1, -ETA0 / z0[0]
            else:
                gp, V, I, Vm, Im, E = tr[j - 1]
                c = n + 2 * n * (j - 1)
                pose(l, c, np.hstack([V * E, Vm]))
                pose(m, c, np.hstack([I * E, Im]) * ETA0)
            if j == ns:
                pose(l, N - n, -eye), pose(m, N - n, -y0 * ETA0)
            else:
                gp, V, I, Vm, Im, E = tr[j]
                c = n + 2 * n * j
                pose(l, c, -np.hstack([V, Vm * E]))
                pose(m, c, -np.hstack([I, Im * E]) * ETA0)
        if ns == 1:
            A = np.zeros((N, N), complex)
            for l, c, m in blocs:
                A[l:l + m.shape[0], c:c + m.shape[1]] = m
            return np.linalg.solve(A, rhs), tr
        ii, jj, vv = [], [], []
        for l, c, m in blocs:
            a_, b_ = np.nonzero(m)
            ii.append(a_ + l), jj.append(b_ + c), vv.append(m[a_, b_])
        A = coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))),
                       shape=(N, N)).tocsc()
        return splu(A).solve(rhs), tr

    def S(self, f):
        """(S11, S21) du mode TE10, chacun référé à son propre guide."""
        x, _ = self._systeme(f)
        n = len(self.modes)
        s11, s21 = x[0], x[-n]
        if self.sigma:
            al = attenuation_te10(f, self.a, self.b, self.sigma) * self.L
            s11, s21 = s11 * np.exp(-al), s21 * np.exp(-al)
        return s11, s21

    def balayage(self, freqs):
        return np.array([self.S(f) for f in np.atleast_1d(freqs)]).T

    def amplitudes(self, f, z):
        """V_n(z) dans le repère tournant, y compris dans les guides droits
        d'accès (z < 0 et z > L). Forme (nb_modes, len(z)). Sans pertes."""
        x, tr = self._systeme(f)
        g = self._droit(f)[0]
        n = len(g)
        z = np.atleast_1d(np.asarray(z, float))
        V = np.zeros((n, len(z)), complex)
        for i, zi in enumerate(z):
            if zi <= 0:
                V[:, i] = x[:n] * np.exp(g * zi)
                V[0, i] += np.exp(-g[0] * zi)
            elif zi >= self.L:
                V[:, i] = x[-n:] * np.exp(-g * (zi - self.L))
            else:
                j = min(np.searchsorted(self.bords, zi, "right") - 1, self.ns - 1)
                gp, Vp, _, Vm, _, _ = tr[j]
                c = n + 2 * n * j
                V[:, i] = (Vp @ (x[c:c + n] * np.exp(-gp * (zi - self.bords[j])))
                           + Vm @ (x[c + n:c + 2 * n] * np.exp(-gp * (self.bords[j + 1] - zi))))
        return V

    def angle(self, z):
        """Angle mécanique φ(z) de la section."""
        return profil(np.clip(z, 0, self.L), self.L, self.theta, self.type, self.r)[0]

    def champ(self, V, u, v):
        """Champ (E_u, E_v) complexe aux points (u, v) pour un vecteur V."""
        F = np.array([champ_modal(q, u, v, self.a, self.b)[:2] for q in self.modes])
        return np.tensordot(V, F[:, 0], 1), np.tensordot(V, F[:, 1], 1)

    def polarisation(self, f, z):
        """Orientation (rad) du champ au centre du guide par rapport à sa
        direction d'entrée : angle mécanique + écart dû aux modes couplés."""
        z = np.atleast_1d(z)
        eu, ev = self.champ(self.amplitudes(f, z).T, np.zeros(1), np.zeros(1))
        eu, ev = eu[:, 0], ev[:, 0]
        # grand axe de l'ellipse ; écart compté dans le sens de φ (−u est à +90° de v)
        ecart = 0.5 * np.arctan2(-2 * np.real(eu * ev.conj()), np.abs(ev)**2 - np.abs(eu)**2)
        chi = 0.5 * np.arcsin(np.clip(2 * np.imag(eu * ev.conj())
                                      / (np.abs(eu)**2 + np.abs(ev)**2), -1, 1))
        return self.angle(z) + ecart, ecart, chi


# --------------------------------------------------------------------------
# 5. Modèle de ligne équivalente (torsade uniforme)
# --------------------------------------------------------------------------
def ligne_equivalente(f, a, b, p, nb_modes=48):
    """β' de la torsade et contraste d'impédance ρ, extraits du mode propre
    dominant : S11 ≈ jρ·sin(β'L) au premier ordre en ρ."""
    t = Torsade(a, b, 1.0, p, nb_modes=nb_modes)
    gam, V, I = t.modes_torsades(f, p)
    k = np.argmax(np.where(np.abs(gam.real) < 1e-6 * np.abs(gam).max(), np.abs(V[0]), 0))
    z = (V[0, k] / I[0, k]).real
    z0 = guide_droit(f, a, b)["Z"]
    return abs(gam[k].imag), (z - z0) / (z + z0), z


def s11_ligne(f, a, b, L, theta, nb_modes=48):
    bt, rho, _ = ligne_equivalente(f, a, b, theta / L, nb_modes)
    e = np.exp(-2j * bt * L)
    return rho * (1 - e) / (1 - rho**2 * e)


# --------------------------------------------------------------------------
# 6. Indicateurs et optimisation
# --------------------------------------------------------------------------
def dB(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def rho_vers_tos(s11):
    m = np.minimum(np.abs(s11), 0.999999)
    return (1 + m) / (1 - m)


def pente_arete(a, b, p):
    """Inclinaison (rad) de l'arête du guide par rapport à l'axe : indicateur
    de sévérité mécanique de la torsion."""
    return np.arctan(np.abs(p) * np.hypot(a, b) / 2)


def etude_longueur(f, a, b, theta, longueurs, **kw):
    return np.array([Torsade(a, b, L, theta, **kw).S(f) for L in longueurs]).T


def pire_s11(L, freqs, a, b, theta, **kw):
    return dB(Torsade(a, b, L, theta, **kw).balayage(freqs)[0]).max()


def optimiser(a, b, theta, f0, bande, cible_dB, L_min, L_max, pente_max=np.pi,
              nf=9, pas=1e-3, **kw):
    """Plus courte longueur telle que max|S11| ≤ cible sur toute la bande et
    que l'inclinaison des arêtes ne dépasse pas `pente_max`.

    Balayage (la fonction oscille : un optimiseur local serait piégé) puis
    dichotomie sur la première longueur admissible.
    Renvoie (L ou None, longueurs, pire S11 en dB, admissible).
    """
    freqs = np.linspace(*bande, nf) if bande[1] > bande[0] else np.array([f0])
    crete = {"Uniforme": 1, "Cosinus surélevé": 2}.get(
        kw.get("type_", "Uniforme"), 1 / (1 - min(kw.get("r", 0.3), 0.5)))
    Ls = np.arange(L_min, L_max + pas / 2, pas)
    crit = np.array([pire_s11(L, freqs, a, b, theta, **kw) for L in Ls])
    ok_L = lambda L: pente_arete(a, b, crete * theta / L) <= pente_max
    ok = (crit <= cible_dB) & np.array([ok_L(L) for L in Ls])
    if not ok.any():
        return None, Ls, crit, ok
    i = int(np.argmax(ok))
    if i == 0:
        return Ls[0], Ls, crit, ok
    lo, hi = Ls[i - 1], Ls[i]
    for _ in range(8):
        mid = (lo + hi) / 2
        if ok_L(mid) and pire_s11(mid, freqs, a, b, theta, **kw) <= cible_dB:
            hi = mid
        else:
            lo = mid
    return hi, Ls, crit, ok
