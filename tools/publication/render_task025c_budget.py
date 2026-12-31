"""Plot the pre-registered first-orientation macro-AP / logical encoder budget and tabulate all measured rows."""
import argparse,json,math,pathlib
def render(aggregate,destination):
 d=json.loads(pathlib.Path(aggregate).read_text('utf8'))
 if d.get('status')!='EXPLORATORY_EXTERNAL' or d['independent_primary']['status']!='PASS':raise ValueError('only verified two-class scored aggregates')
 rows={z['lamps']:z for z in d['macro_mechanism'] if z['group']==0}
 if set(rows)!={4,6,8,12}: raise ValueError('missing fixed budgets')
 colors={'A':'#3368a4','B':'#25805c','R':'#737780','C':'#bc4a24','Full':'#735495'}
 pts={k:[(L*({'A':1,'Full':4}.get(k,2)),rows[L]['macro_AP'][k]*100,L) for L in sorted(rows)] for k in colors}
 mx=max(y for vv in pts.values() for _,y,_ in vv);ymax=min(100,max(5,math.ceil(mx/5)*5));x0=78;x1=854;y0=334;y1=84
 X=lambda z:x0+z/50*(x1-x0);Y=lambda v:y0-v/ymax*(y0-y1)
 h=['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="422" viewBox="0 0 930 422" role="img" aria-labelledby="title desc">','<title id="title">CSEM-MISD: first-group macro Pixel AP and logical query budget</title>','<desc id="desc">Two product categories with equal weights; points correspond to 4, 6, 8 and 12 lamps. Higher is better. The x-axis is a budget, not measured latency.</desc>','<rect width="930" height="422" fill="white"/>','<g font-family="Arial,Helvetica,sans-serif" fill="#202737">','<text x="30" y="32" font-size="20" font-weight="bold">First fixed orientation: macro Pixel AP vs. logical encodings</text>','<text x="30" y="56" font-size="13">Gear and screw weighted equally; each method connects L = 4, 6, 8 and 12 in that order.</text>']
 for t in range(6):
  y=ymax*t/5;h.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="#e3e7ed"/><text x="{x0-9}" y="{Y(y)+4:.1f}" font-size="11" text-anchor="end">{y:g}%</text>')
 for x in (0,4,8,12,16,24,32,40,48):
  h.append(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{y0}" y2="{y0+5}" stroke="#7a8491"/><text x="{X(x):.1f}" y="{y0+20}" font-size="11" text-anchor="middle">{x}</text>')
 h.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke="#7a8491"/><text x="470" y="377" text-anchor="middle" font-size="13">Logical encoder queries per view (not wall-clock time)</text>')
 for i,(name,vs) in enumerate(pts.items()):
  col=colors[name];poly=' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y,_ in vs)
  h.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.5"/>')
  for x,y,L in vs:
   h.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" fill="{col}" stroke="white" stroke-width="0.8" r="4"><title>{name}; {L} lamps; {x} encodings; {y:.3f}% AP</title></circle>')
  lx=115+i*144;h.append(f'<line x1="{lx}" x2="{lx+25}" y1="404" y2="404" stroke="{col}" stroke-width="3"/><text x="{lx+31}" y="408" font-size="13">{name}</text>')
 h.extend(['</g>','</svg>']);pathlib.Path(destination).write_text('\n'.join(h)+'\n',encoding='utf8')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--aggregate',required=True);a.add_argument('--output',required=True);v=a.parse_args();render(v.aggregate,v.output)
