"""Assemble gabarit.html et moteur.js en un seul fichier autonome : ../index.html"""
import pathlib

ici = pathlib.Path(__file__).resolve().parent
js = (ici / "moteur.js").read_text(encoding="utf-8").split("if (typeof module")[0]
page = (ici / "gabarit.html").read_text(encoding="utf-8").replace("/*MOTEUR*/", js)
(ici.parent / "index.html").write_text(page, encoding="utf-8")