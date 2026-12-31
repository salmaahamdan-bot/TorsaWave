"""Tests du modèle : python -m pytest -q"""
import csv
import pathlib

import numpy as np
import pytest

import torsade as tw

A, B, F = 22.86e-3, 10.16e-3, 10e9


def test_valeurs_du_sujet():
    g = tw.guide_droit(F, A, B)
    assert g["fc"] / 1e9 == pytest.approx(6.56, abs=5e-3)
    assert g["lambda_g"] * 1e3 == pytest.approx(39.71, abs=5e-3)
    assert g["Z"] == pytest.approx(499.0, abs=0.05)
    assert g["beta"] == pytest.approx(158.2, abs=0.05)


def test_modes_normes_et_orthogonaux():
    t, w = np.polynomial.legendre.leggauss(40)
    U, V = np.meshgrid(t * A / 2, t * B / 2, indexing="ij")
    W = np.outer(w, w) * A * B / 4
    e = np.array([tw.champ_modal(q, U, V, A, B)[:2] for q in tw.liste_modes(A, B, 16)])
    assert np.allclose(np.einsum("mkij,nkij,ij->mn", e, e, W), np.eye(16), atol=1e-10)


def test_guide_droit_si_angle_nul():
    s11, s21 = tw.Torsade(A, B, 0.05, 0.0).S(F)
    assert abs(s11) < 1e-12
    assert s21 == pytest.approx(np.exp(-1j * tw.guide_droit(F, A, B)["beta"] * 0.05))


@pytest.mark.parametrize("prof", tw.PROFILS)
@pytest.mark.parametrize("f", [8.2e9, 12.4e9])
def test_conservation_energie(prof, f):
    s11, s21 = tw.Torsade(A, B, 0.03, np.pi / 2, prof, nb_modes=24).S(f)
    assert abs(s11) ** 2 + abs(s21) ** 2 == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize("prof", tw.PROFILS)
def test_profil_coherent(prof):
    z = np.linspace(0, 0.05, 4001)
    phi, p = tw.profil(z, 0.05, 1.3, prof)
    assert phi[0] == 0 and phi[-1] == pytest.approx(1.3)
    assert np.allclose(np.gradient(phi, z)[2:-2], p[2:-2], atol=0.03)


def test_sens_de_rotation_indifferent():
    a = tw.Torsade(A, B, 0.03, np.pi / 2, nb_modes=24).S(F)
    b = tw.Torsade(A, B, 0.03, -np.pi / 2, nb_modes=24).S(F)
    assert np.allclose(a, b)


def test_decoupage_en_tranches():
    """Une torsade uniforme découpée en tranches redonne la solution directe."""
    t = tw.Torsade(A, B, 0.03, np.pi / 2, tw.PROFILS[1], r=1e-9, nb_modes=16, tranches=10)
    u = tw.Torsade(A, B, 0.03, np.pi / 2, nb_modes=16)
    assert np.allclose(t.S(F), u.S(F), atol=1e-7)


def test_champ_continu_aux_jonctions():
    t = tw.Torsade(A, B, 0.03, np.pi / 2, nb_modes=24)
    for z in (0, 0.03):
        g, d = t.amplitudes(F, [z - 1e-9, z + 1e-9]).T
        assert np.allclose(g, d, atol=1e-5)


def test_champ_tourne_de_theta():
    t = tw.Torsade(A, B, 0.043, np.pi / 2)
    pol, _, chi = t.polarisation(F, [-0.04, 0.043 + 0.04])
    assert np.degrees(pol) == pytest.approx([0, 90], abs=0.1)
    assert np.degrees(chi) == pytest.approx([0, 0], abs=0.1)


def test_accord_elements_finis():
    """Résultats FEM enregistrés par validation_fem.py."""
    fic = pathlib.Path(__file__).with_name("validation_fem.csv")
    prof = {"U": "Uniforme", "C": "Cosinus surélevé"}
    for l in csv.DictReader(fic.open()):
        s11, s21 = tw.Torsade(A, B, float(l["L_mm"]) * 1e-3, np.radians(float(l["angle_deg"])),
                              prof[l["profil"]]).S(float(l["f_GHz"]) * 1e9)
        ref = 10 ** (float(l["S11_FEM_dB"]) / 20)
        assert abs(abs(s11) - ref) < 0.006
        assert abs(np.degrees(np.angle(s21)) - float(l["arg_S21_FEM_deg"])) < 2.5


def test_optimiseur():
    L, *_ = tw.optimiser(A, B, np.pi / 2, F, (F, F), -20, 0.01, 0.04, nb_modes=16)
    assert tw.dB(tw.Torsade(A, B, L, np.pi / 2, nb_modes=16).S(F)[0]) <= -20
    assert tw.dB(tw.Torsade(A, B, L - 2e-4, np.pi / 2, nb_modes=16).S(F)[0]) > -20