"""Build deidentified tables and interval diagrams from the one sealed score receipt.
This exporter never reads original identities, images, labels, prediction arrays or full resamples.
Usage: python public_tables.py <sealed-private-score-out> <historical-ViTB-H-anchor.json> <fresh-public-dir>
"""
import sys,json,csv,html,math
from pathlib import Path
from statistics import mean

def load(p):return json.loads(Path(p).read_bytes())
def table(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def ci(r,key):
    return r.get(key) or (None,None)
def avg(xs):return mean(xs) if xs and all(x is not None for x in xs) else None
def chart(path,points,title):
    points=[(label,d) for label,d in points if d.get('point_pp') is not None and d.get('ordinary95') is not None]
    w=720;h=95+65*max(len(points),1);L,R=180,690;ys=[70+65*i for i in range(len(points))]
    limits=[0.]+[x for _,v in points for x in [v['point_pp'],*(v.get('adjusted97_5') or v['ordinary95']),*v['ordinary95']]]
    a,b=min(limits),max(limits);span=max(b-a,.1);a-=span*.13;b+=span*.13
    xx=lambda x:L+(x-a)/(b-a)*(R-L)
    g=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{html.escape(title)}</title><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#1e293b">',f'<text x="18" y="24" font-size="16" font-weight="bold">{html.escape(title)}</text>',f'<text x="18" y="43" font-size="11">Pixel AP difference (percentage points); thick: 95%, thin: adjusted 97.5%</text>',f'<line x1="{xx(0):.2f}" x2="{xx(0):.2f}" y1="52" y2="{h-30}" stroke="#718096" stroke-dasharray="4 3"/>']
    for (label,r),y in zip(points,ys):
        t=r['point_pp'];lo,hi=ci(r,'ordinary95');al,ah=ci(r,'adjusted97_5')
        g.append(f'<text x="14" y="{y+4}" font-size="14">{html.escape(label)}</text>')
        if al is not None:g.append(f'<line x1="{xx(al):.2f}" x2="{xx(ah):.2f}" y1="{y}" y2="{y}" stroke="#527a91" stroke-width="2"/>')
        g.append(f'<line x1="{xx(lo):.2f}" x2="{xx(hi):.2f}" y1="{y}" y2="{y}" stroke="#225777" stroke-width="6"/><circle cx="{xx(t):.2f}" cy="{y}" r="5" fill="#c64f2d"/><text x="{L}" y="{y+21}" font-size="11">{t:+.4f} pp; 95% [{lo:+.4f}, {hi:+.4f}]</text>')
    if not points:g.append('<text x="18" y="76">NA: no defined common pair.</text>')
    g.append(f'<text x="{L}" y="{h-8}" font-size="10">{a:.3f}</text><text x="{R-30}" y="{h-8}" font-size="10">{b:.3f}</text></g></svg>')
    path.write_text(''.join(g)+'\n',encoding='utf-8')

def main():
    inp=Path(sys.argv[1]);hist=load(sys.argv[2]);dest=Path(sys.argv[3]);dest.mkdir(exist_ok=False)
    z=load(inp/'results.json');avail=z['available'];classes=sorted(z['P_A_area']);methods=('A','B','P','C20','R20','B40')
    assert len(classes)==10 and z['attempt']==1 and z['new_model_calls']==0 and z['original_score_attempts']==0
    pts=[];nrs=[];gaps=[];quality=[];mac=[];cu=[];leave=[];fig=[];did=[]
    for v in avail:
        mr=z['summary']['masks'][v]; md=mr['macro_methods']
        for c in classes:
            for m in methods:
                p=load(inp/f'point-{c}-{v}-{m}.json');assert (p['scope'],p['category'],p['method'])==(v,c,m)
                if p['draw_sha256']!=z['draws_sha256'][f'{c}-{v}-{m}.npy'] or p['weight_sha256']!=z['weight_sha256'][c]:raise ValueError('row seal')
                r=dict(mask=v,category=c,method=m,AP=p['AP'],cut=p['cut'],**p['risk'])
                for k in ('AUPRO30','AUPRO05'):
                    u=p[k];r[k]=u['value'];r[k+'_status']=u['status']
                    if u['value'] is None:gaps.append(dict(mask=v,category=c,method=m,endpoint=k,status=u['status'],reason=u.get('reason',u.get('correction_site','not defined'))))
                pts.append(r)
                for n in p['near']:nrs.append(dict(mask=v,category=c,method=m,**n))
        for m in methods:
            rs=[r for r in pts if r['mask']==v and r['method']==m]
            ma={'mask':v,'method':m,'AP':md[m]['AP'],'AP95_lo':md[m]['ordinary95'][0] if md[m]['ordinary95'] else None,'AP95_hi':md[m]['ordinary95'][1] if md[m]['ordinary95'] else None}
            for k in ('AUPRO30','AUPRO05','fixed_recall','normal_bg_fpr','abnormal_bg_fpr','tiny_PRO','tiny_region_recall','PRO','region_recall'):ma[k]=avg([r[k] for r in rs]);ma[k+'_defined_classes']=sum(r[k] is not None for r in rs)
            mac.append(ma)
        for name,r in mr['paired_contrasts'].items():
            lo,hi=ci(r,'ordinary95');al,ah=ci(r,'adjusted97_5');row=dict(family=v,contrast=name,point_pp=r['point_pp'],positive_classes=r['positive_classes'],ordinary95_lo=lo,ordinary95_hi=hi,adjusted97_5_lo=al,adjusted97_5_hi=ah,verdict=r['verdict'],criteria=json.dumps(r.get('criteria',{}),sort_keys=True))
            cu.append(row)
            for c in classes:leave.append(dict(family=v,contrast=name,category=c,category_pp=r['per_class_pp'][c],leave_one_pp=r['leave_one_pp'][c]))
            if name in ('C20-B','C20-B40'):fig.append((v+' '+name,r))
    for k,r in z['summary']['difference_in_differences'].items():
        if not isinstance(r,dict):continue
        lo,hi=ci(r,'ordinary95');al,ah=ci(r,'adjusted97_5')
        cu.append(dict(family='DID N-H',contrast=k,point_pp=r['point_pp'],positive_classes=r['positive_classes'],ordinary95_lo=lo,ordinary95_hi=hi,adjusted97_5_lo=al,adjusted97_5_hi=ah,verdict='DESCRIPTIVE; CI crossing zero does not establish equivalence'))
        for c in classes:leave.append(dict(family='DID N-H',contrast=k,category=c,category_pp=r['per_class_pp'][c],leave_one_pp=r['leave_one_pp'][c]))
        did.append((k,r))
    if len(avail)<2:gaps.append(dict(mask='H/N',category='ALL',method='ALL',endpoint='paired difference in differences',status='NA_SINGLE_SCOPE',reason='one mask definition not independently admitted'))
    for c,x in z['P_A_area'].items():
        if x.get('status')!='PASS':gaps.append(dict(mask='H/N',category=c,method='P',endpoint='equal per-item alarm area',status=x['status'],reason='class contains an area mismatch; do not claim matched area'))
    gaps.append(dict(mask='H only',category='ALL',method='ViT-B vs ViT-S',endpoint='cross-backbone interaction CI',status='NA_DIFFERENT_BOOTSTRAP_ROWS',reason='archived B seed 420123 vs S seed 420232; not the same resamples'))
    gaps.append(dict(mask='N',category='ALL',method='ViT-B',endpoint='all N metrics',status='NOT_AUTHORIZED',reason='no B/N run; no attribution of B/H versus S/N to backbone'))
    table(dest/'class-method-points.csv',pts);table(dest/'macro-methods.csv',mac);table(dest/'near-fpr.csv',nrs)
    near_macro=[]
    for v in avail:
        for m in methods:
            for t in (.5,.75,.9):
                for rad in (7,14):
                    rr=[r for r in nrs if r['mask']==v and r['method']==m and r['target']==t and r['radius']==rad]
                    near_macro.append(dict(mask=v,method=m,target=t,radius=rad,macro_actual_recall=avg([r['actual_recall'] for r in rr]),macro_near_fpr=avg([r['near_fpr'] for r in rr]),defined_classes=sum(r['near_fpr'] is not None for r in rr),total_classes=len(rr)))
    table(dest/'near-fpr-macro.csv',near_macro);table(dest/'contrasts-and-did.csv',cu);table(dest/'class-deltas-leave-one.csv',leave)
    table(dest/'mask-overlap.csv',[dict(category=c,**z['mask_comparison'][c]) for c in z['mask_comparison']] or [dict(status='NA_SINGLE_SCOPE')])
    table(dest/'area-identity.csv',[dict(category=c,**v) for c,v in z['P_A_area'].items()]);table(dest/'failures-and-missing.csv',gaps)
    table(dest/'populations.csv',[dict(mask=v,category=c,**z['populations'][v][c]) for v in avail for c in classes])
    table(dest/'backbone-H-only.csv',[dict(method=m,ViTB_H_AP=hist['macro_proportion'][m]['AP'],ViTS_H_AP=z['summary']['masks']['H']['macro_methods'][m]['AP'] if 'H' in avail else None,interaction_CI='NA_DIFFERENT_RESAMPLING') for m in methods])
    chart(dest/'primary-intervals.svg',fig,'Within-mask complementary sampling contrasts')
    chart(dest/'did-intervals.svg',did,'Sensitivity: paired N minus H changes')
    return 0
if __name__=='__main__':sys.exit(main())
