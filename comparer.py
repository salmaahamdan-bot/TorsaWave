"""Vérifie que moteur.js donne les mêmes résultats que torsade.py (nécessite node)."""
import json
import pathlib
import subprocess
import sys

import numpy as np

ici = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ici.parent))
import torsade as tw

A, B = 22.86e-3, 10.16e-3
CAS = [(A, B, L, t, "uniforme", 48, f) for L in (.012, .0231, .0431, .12) for t in (45, 90, 180) for f in (8.2e9, 10e9, 12.4e9)]
CAS += [(A, B, .05, 90, k, 24, f) for k in ("cosinus", "trapeze") for f in (8.2e9, 10e9)]
CAS += [(10.668e-3, 4.318e-3, .03, 90, "uniforme", 48, 22e9), (30e-3, 20e-3, .2, 180, "uniforme", 48, 6.5e9), (A, B, .05, 0, "uniforme", 24, 10e9)]
js = """
const M=require(process.argv[1])(),c=JSON.parse(process.argv[2]);let t=Date.now();
const r=c.map(([a,b,L,t,type,nb,f])=>{const o={a,b,L,th:t*Math.PI/180,type,r:.3,nb},x=M.resoudre(o,f,{acces:.02}),q=x.champ;
const k=q.reduce((m,p,i)=>Math.abs(p.z-L/4)<Math.abs(q[m].z-L/4)?i:m,0);
return [x.s11.r,x.s11.i,x.s21.r,x.s21.i,q[k].z,...q[k].r.slice(0,4),...q[k].i.slice(0,4)]});
console.error('ms/cas',(Date.now()-t)/c.length);console.log(JSON.stringify(r))"""
res = json.loads(subprocess.run(["node", "-e", js, str(ici / "moteur.js"), json.dumps(CAS)],
                                check=True, stdout=subprocess.PIPE, text=True).stdout)
noms = {"uniforme": tw.PROFILS[0], "trapeze": tw.PROFILS[1], "cosinus": tw.PROFILS[2]}
pire = [0, 0]
for c, r in zip(CAS, res):
    a, b, L, t, k, nb, f = c
    o = tw.Torsade(a, b, L, np.radians(t), noms[k], .3, nb, tranches=32)
    s = o.S(f)
    ec = max(abs(s[0] - complex(*r[:2])), abs(s[1] - complex(*r[2:4])))
    V = o.amplitudes(f, r[4])[:4, 0]
    ev = np.abs(V - (np.array(r[5:9]) + 1j * np.array(r[9:13]))).max()
    pire = [max(pire[0], ec), max(pire[1], ev)]
    if max(ec, ev) > 1e-6:
        print("ÉCART", c, ec, ev)
print(f"{len(CAS)} cas — écart maximal : S {pire[0]:.1e}, champ {pire[1]:.1e}")
sys.exit(int(max(pire) > 1e-6))