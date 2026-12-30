"""Compare the beam solver with textbook formulas for thousands of cantilevers."""
from modules.hephaestus.mech.fem import parse,solve
import math,collections,itertools,json
cases=collections.defaultdict(list)
for L,E,I,F in itertools.product([.5,1,2,4,6],[70,110,200,210],[2,8,32,128],[1,2,5,10,20]):
 for u,f,mode in [('N',1,'point'),('kN',1000,'point'),('MN',1000000,'point'),('lbf',4.4482216,'point'),('N/m',1,'udl'),('N/mm',1000,'udl'),('kN/m',1000,'udl'),('kN/mm',1000000,'udl'),('kN·m',1000,'moment'),('kN·ft',304.8,'moment')]:
  name=mode+' '+u;P=F*f; EI=E*1e9*I*1e-6
  if mode=='point':load=f'B 0 -{F} {u}';D=P*L**3/(3*EI);M=P*L
  elif mode=='udl':load=f'udl A-B -{F} {u}';D=P*L**4/(8*EI);M=P*L**2/2
  else:load=f'moment B -{F} {u}';D=P*L**2/(2*EI);M=P
  q=f'frame; nodes: A 0 0, B {L} 0; members: A-B; supports: A fixed; loads: {load}; section: E {E} GPa, A 3000 mm2, I {I}e6 mm4, depth 200 mm'
  try:
   r=solve(parse(q));a=-r['displacements']['B'][1]/D;b=r['reactions']['A'][2]/M
   cases[name].append([a,b])
  except Exception as e:print('error',repr(e));raise
for name,v in cases.items():
 print(name,len(v),sum(all(math.isclose(t,1,rel_tol=1e-7) for t in pair) for pair in v),[round(min(x),8) for x in zip(*v)],[round(max(x),8) for x in zip(*v)])

assert len(cases) == 10
for name, ratios in cases.items():
    assert len(ratios) == 400, name
    assert all(math.isclose(x, 1., rel_tol=1e-7) for pair in ratios for x in pair), name
