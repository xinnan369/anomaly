"""Construct an auditable crosswalk, bibliography trace, and fitted-source integrity ledger; no network."""
from pathlib import Path
import csv,json,re,hashlib,subprocess
R=Path(__file__).resolve().parents[2]; D=R/'results/task025d'; P=R/'paper/task025d'; PR=D/'inputs/provenance'
def read(p,sep=','):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))
def write(name,rows):
 with (D/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
sources=read(D/'source-index.csv');lk={r['path']:r for r in sources}
def evidence(*keys):
 rows=[]
 for key in keys:
  matches=[r for k,r in lk.items() if k==key or k.endswith('/'+key)]
  assert len(matches)==1,(key,len(matches))
  rows+=matches
 return rows
claims=[]
def add(name,location,quantity,keys,selector,formula,scope):
 for r in evidence(*keys):
  claims.append(dict(claim=name,manuscript_location=location,quantity_and_unit=quantity,commit=r['commit'],path=r['path'],source_blob_sha256=r['sha256'],row_column_or_function=selector,calculation_or_evidence=formula,scope_and_uncertainty=scope))
m='Abstract; Table 1; Results 5.1-2; Discussion; Conclusion'
for block,ids in [('VICAD-B-H',['vitb19-points.csv']),('VICAD-S-H',['vits23a-points.csv']),('VICAD-S-N',['vits23a-points.csv']),('Eyecandies',['posthoc-run/summary.json']),('CSEM-MISD',['real/budget.csv'])]:
 ar=next(x for x in read(D/'main-results.csv') if x['block']==block)
 for pair in ('C-B','C-Full'):
  a=next(x for x in read(D/'main-results.csv') if x['block']==block and x['contrast']==pair)
  isreal=block=='CSEM-MISD'; key='pixel_AP_percent, lights=6, rotation=0' if isreal else ('AP fraction by category/arm, filter H or N as named' if block!='Eyecandies' else 'aggregate_metrics.by_class[category].methods[method].ap_fraction; public projection eye-class-ap.csv')
  add(block+' '+pair+' points',m,f"B={a['ap_b_pct']}; C={a['ap_c_pct']}; Full={a['ap_full_pct']} %; diff={a['delta_pp']} pp; {a['positive_categories']}/{a['classes']} positive",ids,key,'Equal-category arithmetic mean of classwise pixel AP; subtract same-support comparator. Input fractions x100 except budget.csv (already %).','H and N share predictions. Eye combines initial seven and three frozen post-hoc snapshots. CSEM: 2 categories, 76 parts; not a pooled cross-study sample.')
  add(block+' '+pair+' inference','Table 1 and protocol',f"95% [{a['ci95_lo_pp']}, {a['ci95_hi_pp']}] pp; {a['adjusted_level_pct']}% [{a['adjusted_lo_pp']}, {a['adjusted_hi_pp']}] pp; decision={a['decision']}",['real/primary.csv' if isreal else 'ap-effects.csv'],('comparison='+pair+'; ci95_low/high_pp, ci97_5_low/high_pp' if isreal else block+' and canonical contrast; lo95/hi95, adjusted_lo/hi, adjusted_nominal_pct'),'Read both interval endpoints from the paired, specimen-level historical receipt. Apply original strict lower-bound and direction rules, not tests of equality.','Independent arithmetic on point estimates and decisions in this revision; no private specimen predictions or new bootstrap draws.')
add('Phase geometry','Methods §3.1; Fig. 1','448 pixels, 14-pixel patches, 7-pixel offsets, 63 nodes, 224-pixel readout',['phase-geometry.csv','tools/task025c/method.py'],'phase offsets/valid grids; align; score comparisons','valid native support, inverse-map clamping and bilinear resampling; check against frozen implementation','Schematic, not a measured motion or spatial registration.')
add('Objective and signs','Methods §3.2 Eqs. 1–2; Fig. 1','OD/HV ±W; Q_C and Q_R',['tools/task025c/method.py','matched-allocations.csv'],'matching normal loss and final selected keys; allocation only among normal fit objects','W=(O-H-V+D)/4. Exact rational unit test enumerates all sign draws; average over independent signs removes cross terms; fixed deployment draw is not expectation.','Identity is pre-rounding at common nodes; no transfer/ranking/alert guarantee.')
add('Historical class reversals; mask interaction','Results and Figs. 7–8; Supplement','AP and interaction pp, mask pixel counts and overlaps',['class-ap-effects.csv','mask-overlap.csv','mask-populations.csv'],'category x paired contrast and mask, interactions H/N; observed common predictions','Keep all 10 categories, including Holder/Cube and snapshot failures recovered post hoc; report H/N unlike populations without independent replication.','Source receipt; archived summaries, no new masks or per-pixel counts.')
add('Historical L2 mechanism','Results §5.3; Fig. 4','fit objective ratio; realized MSE and C-R AP',['D/data/mechanism.csv','ap-effects.csv'],'C vs R controls added contribution of fitting at equal logical encodes','Report fit objective separately from held-out scores and ranking AP.','Caption interval is the historical paired receipt, not an estimated causal effect.')
for r in read(D/'directions.csv'):
 a='lights='+r['lights']+', rotation='+r['rotation']
 add('Group '+r['lights']+'/'+r['rotation'],'Fig. 3; §5.2','C−B '+r['C_minus_B_AP_pp']+'; C−Full '+r['C_minus_Full_AP_pp']+' pp',['real/budget.csv','real/direction_sensitivity.csv'],a+'; B,C,Full pixel_AP_percent, and stored first/min/max ranges across rotations per method','Mean each arm across gear and screw; difference of those means. Check against original direction-range envelope.','All 9 retained; only 6/0 primary. Same 76 specimens; lines are not uncertainty or independent replicates.')
add('External mechanism','§5.2','pixel MSE ratio C/B 0.4433679, C/R 0.9780124; node 0.4433170, 0.9736975; C−R AP −0.01046 pp',['real/aggregate.json','real/mechanism.csv','real/budget.csv'],'6/0; rows[].mse_to_full pixel or node all, category/method; mechanism Q; budget R,C','Divide the arithmetic mean of gear+screw errors for C by the corresponding comparator mean. Do not average the two within-product ratios; subtract equally weighted AP separately.','MSE reference is Full, not annotation. Test MSE distinct from normal Q and AP.')
add('External acquisition','Protocol; Supplement','10 training normal references + 6 calibration normals/category; 19+19 test/category',['source-audit.json','real/aggregate.json','reports/TASK-025C-CSEM-TRANSFER.md'],'population and fixed author split; normal anatomy/defect masks; source audit; R4','35+35 total per product; 16+16 training (training defect cases not fitted); test 19+19. Washers excluded.','Captured images not redistributed; CSEM-MISD v0.2.0 exact DOI. No new scoring or access to labels.')
add('External cost','§5.4','12 vs 24 logical/pass; 1,536 fit/cal +480 replay +3,648 test encodes; bank 731,567,996 bytes; fit GPU allocated 239,593,984 bytes',['real/aggregate.json'],'resource_accounting and query_budget_note','Physical accounting belongs to archived all-arm multi-group workflow; logical 2L vs 4L independent of measured latency.','GPU numbers historical only; no comparative per-method external latency.')
add('M2AD V3 query cost','Abstract; §5.4; Fig. 5/6','33.49563/33.24892/58.11115 s; 42.78392% saved; P95 63.78073→35.11176 s',['efficiency/by-class.csv','efficiency/overall.csv','efficiency/audit.json','leave-one-class-out.csv','stage-diagnostics-seconds.csv'],'B(B20), C20, B40: mean_s, p95_s; class-level audit and separate stage probes','Average within product then across categories; 100*(1-C20/B40); B20-C20; pooled empirical P95 with equal total weight/class. Leave-one-group numbers are sensitivities.','59 normal development specimens / 1,475 archived calls. Earlier #69 V3 boundary, neither deployment throughput nor CSEM timing.')
add('Offline memory','§5.4','serialized banks vs peak device allocated/reserved bytes',['offline-cost-summary.csv','peak-resources.csv'],'method x storage_bytes_per_class; record x allocated_B/reserved_B; host RSS','Use declared bank accounting and decimal GB; separate peak allocation and reservation.','Peak or build cost cannot be converted directly into query runtime.')
add('C20 fixed D0','§5.5–6; Fig. 8','177/200 (88.5%) normal objects vs 286615/120422400 (0.2380%) normal pixels',['results/task025/a/baseline.csv'],'method=C20, normal_alerts, normal_objects, alarm_pixels and normal_pixels','Sum counts with like denominators; alarm of any above-threshold pixel within an object; strict >1.','Not R95 operating point or independent deployment calibration.')
add('M2AD R95','§5.6','68/200 → 94/200 normal parts; +13 pp ordinary paired 95% [+8,+21]; Motor 2→20/20',['operating_points.csv','paired_ci.csv','class_deltas.csv'],'method=C20; R95; D0 vs D3; fp,tn,tp,fn; paired macro_fpr row; Motor zero tie','Sum per-class FP and normal parts; same cohort/paired objects; 95% interval is receipt on paired differences.','Separate retrospective test-curve thresholds, tied groups >=; not deployed FPR.')
add('Tiny regions and A3','§5.6; Supplement','Tiny/joint recall differences and original paired 95% CI; 60 missing independent normal object scores',['paired_ci.csv','tiny_macro.csv','calibration_gate.json'],'method=C20, tiny-only or joint hits, mask H/N; missing independent normal score set','Retain H/N separately. Tiny-region joint hit needs both object alert and same-view tiny-region hit.','CIs straddle zero; test normals cannot substitute for missing independent calibration. D0/P retained.')
add('CSEM object alarms','§5.6; abstract','D0 and D3 FP each 10/19 gear, 6/19 screw; both TP 19/19/product; frozen tiny hits 189/785 and 37/241, normal pixel FPR 0.132%/0.444%; 0 pp [−2.63158,+10.52632]',['real/object_alarm.csv','real/aggregate.json','real/verification.json','real/localization_risk.csv'],'6/0 C: D0 and D3, FP, TN, TP, FN and aggregate object_D3_minus_D0_primary_group_paired_descriptive','Read counts per class; difference of paired per-product FPRs. Equal counts do not identify the same individuals.','Ordinary historical interval; 1/19 discrete resolution; even zero FP yields 14.59% one-sided 95% upper bound.')
add('Full coverage vs subsets','Table 2; Supplement','10/9/1 baseline support and restricted equal-class AP',['baselines/common-support.csv'],'cohort, native baseline, class coverage and comparator AP on the same support','Describe like-for-like point comparisons only; unavailable saved methods are blank, not zero.','No head-to-head complete PatchCore/AnomalyDINO results; no fabricated or imputed ranks.')
add('Historical review chain','Supplement and all preserved historical figures/tables','section-by-section source IDs and underlying original commits/paths/hashes',['results/task024/claim-ledger.tsv','results/task024/D/source-manifest.csv'],'E01+ IDs, column names, fixed SHA-256 and locator','Use linked R2 manifest for unmodified results beyond the new claim rows.','No recalc claim for historical raw inputs or intervals not included in public blobs.')
write('claim-map.tsv',claims)
texs={k.name:k.read_text(encoding='utf-8') for k in [P/'main.tex',*sorted((P/'sections').glob('*.tex'))]}
locations={}
for fn,txt in texs.items():
 for group in re.findall(r'\\cite\{([^}]+)\}',txt):
  for k in group.split(','):locations.setdefault(k.strip(),set()).add(fn)
old={r['bibkey']:r for r in read(PR/'sources.tsv','\t')}
oldclaim={r['bibkey']:r for r in read(PR/'claim_source_map.tsv','\t')}
new={r['citation_key']:r for r in read(PR/'new-sources.csv')}
current={'bai2022optimal','bonfiglioli2022eyecandies','darcet2024registers','docherty2026upsampling','fu2024featup','hammersley1956antithetic','heckler2026mvtecad2','honzatko2021multilight','wang2025softpatchplus','zhai2026foundad','yang2024denoising','bertoldo2024aupimo','angelopoulos2024crc'}
additional={'cao2026m2ad','zhu2026variety','zhou2026oneshot','nan2026cvad','zhu2026mvn'}
records=[]
for k in sorted(locations):
 if k in old:
  r=old[k];cl=oldclaim[k];v=(r['title'],r['authors_in_publication_order'],r['venue'],r['publication_year'],r['doi_of_cited_version'],r['primary_fulltext_or_publisher'],r['status'],cl['supported_statement'],cl['unsupported_inference_or_boundary'],r['checked_on'])
 elif k in new:
  r=new[k];v=(r['formal_title'],r['published_authors_in_order'],r['formal_venue'],r['year'],r['doi_if_recorded'],r['official_source'],'formal publication; original source records specify early access or proceedings if applicable',r['supported_claim'],r['boundary'],r['checked_utc'])
 else:
  assert k=='honzatko2021csemmisd'
  v=("CSEM-MISD - CSEM's Multi-Illumination Surface Defect Detection Dataset","David Honzátko; Engin Türetken; Siavash A. Bigdeli; Pascal Fua; L. Andrea Dunbar","Zenodo, v0.2.0","2021","10.5281/zenodo.7410513","https://zenodo.org/records/7410513","versioned data release, not a journal or conference article","Version and release metadata; 12 relative directions per elevation.","Record created in 2022, publication date 2021-09-16. Source optical angles are not calibrated; no release of images here.","2027-01-01")
 if k=='honzatko2021multilight':
  v=(*v[:7],'Fixed-camera defect segmentation in the original two-product study; Sec. 4.1 reports 35 intact + 35 defective parts per retained product and reserve after 16+16 training.',v[8],v[9])
 status=('primary publisher/record reopened; metadata and relevant scope checked 2027-01-01' if k in current|{'honzatko2021csemmisd'} else 'current official publisher search record corroborates metadata; historical statement/locator retained' if k in additional else 'unchanged reference; primary metadata or claim locator inherited from pinned R2 verification, not independently re-read in full this revision')
 rec=dict(zip(('title','published_authors','venue','year','doi_when_registered_for_cited_version','primary_url','publication_status','supported_statement','not_supported','frozen_check_date'),v))
 records.append(dict(key=k,cited_in='; '.join(sorted(locations[k])),**rec,verification_scope=status))
assert len(records)==41 and len(set(old)|set(new))==40 and len({r['primary_url'] for r in records})==41
write('reference-check.tsv',records)
print('Trace:',len(claims),'claim x immutable source rows;',len(records),'unique cited references.')
