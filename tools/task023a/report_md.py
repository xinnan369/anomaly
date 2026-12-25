"""Prepare the deidentified scientific section of the TASK-023A report from exported CSVs.
Pure presentation. No prediction/label/draw files; does not change any statistic or decision.
Usage: python -B tools/task023a/report_md.py <public-csv-directory> <new-markdown>
"""
import csv,sys
from pathlib import Path

def load(p):return list(csv.DictReader(Path(p).open(encoding='utf-8')))
def n(s):return float(s) if s not in (None,'','NA') else None
def fmt(s,scale=1,d=4,sign=False):
    x=n(s)
    return 'NA' if x is None else format(x*scale,('+' if sign else '')+'.'+str(d)+'f')
def pp(s):return fmt(s,sign=True)
def pct(s):return fmt(s,100)
def interval(r,left,right):return '['+pp(r.get(left))+', '+pp(r.get(right))+']' if n(r.get(left)) is not None and n(r.get(right)) is not None else 'NA'
def table(out,h,rows):
    out.extend(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|'])
    for row in rows:out.append('|'+ '|'.join(str(x).replace('|','／') for x in row)+'|')
    out.append('')
def build(d):
    methods=('A','B','P','C20','R20','B40')
    ma=load(d/'macro-methods.csv');ms=list(dict.fromkeys(r['mask'] for r in ma))
    rho=load(d/'contrasts-and-did.csv');ar=load(d/'area-identity.csv');mh=load(d/'mask-overlap.csv')
    ps=load(d/'populations.csv');pts=load(d/'class-method-points.csv');bb=load(d/'backbone-H-only.csv')
    out=['# TASK-023A · 封存 ViT-S 预测的双口径事后评价','',
        '**论证范围：同一批已见数据、同一套封存 ViT-S/14-reg4 预测。H 是历史对照，N 是最近邻敏感性口径。两者都是事后评价，均不追认原 TASK-023 预登记通过。**','',
        '## 结论先读','']
    decision={'PASS':'达到','NOT_MET':'未达到','INCONCLUSIVE_UNDEFINED':'无法裁定'}
    for z in ms:
        x=next(r for r in rho if r['family']==z and r['contrast']=='C20-B')
        y=next(r for r in rho if r['family']==z and r['contrast']=='C20-B40')
        out.append(f"- **{z}**：相对同预算 B，C20 的宏 Pixel AP 变化 **{pp(x['point_pp'])} pp**（校正 97.5% CI {interval(x,'adjusted97_5_lo','adjusted97_5_hi')}；正向 {x['positive_classes']}/10），{decision[x['verdict']]}预设三项联合条件。相对 B40 为 **{pp(y['point_pp'])} pp**（校正 97.5% CI {interval(y,'adjusted97_5_lo','adjusted97_5_hi')}），{decision[y['verdict']]} −0.20 pp 非劣界。")
    for x in [r for r in rho if r['family']=='DID N-H']:
        lo,hi=n(x.get('adjusted97_5_lo')),n(x.get('adjusted97_5_hi'))
        message='校正区间无法估计' if lo is None or hi is None else ('校正区间含零，不能据此宣称两种口径等价' if lo<=0<=hi else '校正区间不含零，提示该对照的相对效果随真值口径改变')
        out.append(f"- **差中差 {x['contrast']}**：{pp(x['point_pp'])} pp，校正 97.5% CI {interval(x,'adjusted97_5_lo','adjusted97_5_hi')}；{message}。")
    if len(ms)<2:out.append('- 只有一套口径通过完整十类验证。差中差、排序变化及口径归因为 NA。')
    out.extend(['','## 1. 相同预测、不同真值','',
        '699 件（200 正常、499 异常；Holder 69 件，其他每类 70 件）、每件 12 个视角。10,101,038,592 字节、60 份 FP32 预测来自原十类完整索引；排除先前 Holder 残片。没有训练、拟合、模型推理、原 RGB 读取或阈值调整。物件标签只从已独立核对过官方元数据、且以 SHA 锁定的 seen-only 投影读取。本次重新逐行验 HMAC/类别/标签；未重新开放含训练对象的官方全集，也未以掩膜非空推断标签。','',
        '保管侧核实 120 个类别/视角绑定、5,080 个 L8 原件、50,800 灯槽共享及 33,080 个显式 NoMask。二值非零前景逐灯缩放到 224×224，再作视角内布尔 OR。H：Pillow BILINEAR 后只保留 255；N：Pillow NEAREST 后保留非零。每类原始 C 顺序布尔字节与固定摘要逐一比对；N 同时核实固定数组和逐视角链。评分器只接触脱敏包和只读预测。',''])
    table(out,['口径','正像素','八连通域','tiny（<196 像素）','空视角'],[[z]+[sum(int(r[k]) for r in ps if r['mask']==z) if any(k in r for r in ps) else 'NA' for k in ('positive','regions','tiny','empty_views')] for z in ms])
    if len(ms)==2:
        def total(k):return sum(int(r[k]) for r in mh)
        out.append('H/N 交集 {:,}、并集 {:,}、H 独有 {:,}、N 独有 {:,}，差异 {:,} 像素；{} 个视角有变化。其中 H 空→N 非空 {} 个、N 空→H 非空 {} 个。没有删去空视角或小连通域。'.format(*(total(k) for k in ('intersection','union','H_only','N_only','symmetric_difference','different_views','empty_H_nonempty_N','empty_N_nonempty_H'))))
        out.append('')
    out.extend(['## 2. 六法绝对表现与风险','',
        '每类合池所有像素，同分整体处理，按非插值阶梯面积计算 Pixel AP，再十类等权。下表指标是百分数，不是百分点。AUPRO 是固定 ADEval 的点估计；只在全部十类有值时列宏均值，缺失保留 NA。',''])
    table(out,['口径/方法','Pixel AP (%)','AUPRO@.30 (%)','AUPRO@.05 (%)','tiny-PRO (%)','固定阈值召回 (%)','正常背景 FPR (%)','异常背景 FPR (%)'],[[r['mask']+'/'+r['method']]+[pct(r[k]) for k in ('AP','AUPRO30','AUPRO05','tiny_PRO','fixed_recall','normal_bg_fpr','abnormal_bg_fpr')] for r in ma])
    for z in ms:
        rr=sorted([r for r in ma if r['mask']==z],key=lambda r:-float(r['AP']) if n(r['AP']) is not None else float('inf'))
        out.append(f"- {z} 宏 AP 点估计由高到低："+'、'.join(r['method']+' '+pct(r['AP'])+'%' for r in rr)+'。排名本身不等于显著性。')
    out.extend(['','固定阈值使用原正常校准值（严格 >，B 使用 Bcal）。邻近 FPR 在各法达到 50/75/90% 召回的含同分阈值 ≥ 下，按欧氏距离 (0,7] 和 (0,14] 像素统计；见逐类表和宏表。','',
        '## 3. 配对差、工程阈值及差中差','',
        'seed 420232，NumPy SeedSequence 逐类独立子流，类别内按官方正常/异常分层重抽整件 10,000 次，每件全部视角及六种方法与 H/N 共用完全相同抽样行。宏差是逐抽先逐类再等权平均；CI 为线性百分位。各口径两项主对照是一族，两个差中差另成一族；每族双侧 97.5% 为两项 Bonferroni 校正。描述性对照只列 95%，不追加事后显著性判决。',''])
    table(out,['口径/族','对照','差 (pp)','95% CI (pp)','校正 97.5% CI (pp)','正向类数','工程裁定'],[[r['family'],r['contrast'],pp(r['point_pp']),interval(r,'ordinary95_lo','ordinary95_hi'),interval(r,'adjusted97_5_lo','adjusted97_5_hi'),r['positive_classes']+'/10',decision.get(r['verdict'],'描述性')] for r in rho])
    out.extend(['C20−B 三项条件：点差 ≥+0.20 pp、校正下界 >0、正向至少 7/10 类。C20−B40 只用校正下界 >−0.20 pp 判断非劣，不等于胜出。完整逐项布尔裁定见 contrasts-and-did.csv；class-deltas-leave-one.csv 含逐类点差与逐一去掉一类后的宏差。','',
        'P 对 A 的逐件报警面积：{}/{} 件完全相同，单件最大绝对差 {} 像素。{}'.format(sum(int(r['matches']) for r in ar),sum(int(r['objects']) for r in ar),max(int(r['max_abs_pixel_delta']) for r in ar),'所有类通过。' if all(r['status']=='PASS' for r in ar) else '仅描述实测，不能主张逐件等面积。'),'',
        '## 4. 仅在 H 下对照历史 ViT-B','',
        'ViT-B 取自 #019 历史封存表，不重跑。在与 ViT-S/H 相同的已见队列、视角、H 正像素/区域/tiny 数与历史逐类掩膜摘要下作并列描述。B 档案 seed 420123，S 本次 seed 420232，并非同一重抽行；跨骨干交互区间 NA。**不得把 ViT-S/N 与 ViT-B/H 的差归因于骨干。**',''])
    table(out,['方法','ViT-B/H 宏 AP (%)','ViT-S/H 宏 AP (%)'],[[r['method'],pct(r['ViTB_H_AP']),pct(r['ViTS_H_AP'])] for r in bb])
    out.extend(['历史 B/H：C20−B +0.32948 pp，原普通 95% CI [+0.22002,+0.48103]；C20−B40 +0.00039 pp，原普通 95% CI [−0.03634,+0.03880]。与本次同口径结果并列可比较方向，不能用区间端点相减来检验骨干交互。',''])
    out.append('## 5. 缺失、文件及原研究边界\n')
    for k in ('AUPRO30_status','AUPRO05_status'):
        cnt={}
        for r in pts:cnt[r[k]]=cnt.get(r[k],0)+1
        out.append('- '+k.replace('_status','')+' 状态：'+', '.join(f'{a}={b}' for a,b in sorted(cnt.items()))+'。')
    out.extend(['','[主差区间图](../results/task023a_mask_sensitivity/tables/primary-intervals.svg) · [差中差区间图](../results/task023a_mask_sensitivity/tables/did-intervals.svg) · [完整去敏表、风险及失败/缺失清单](../results/task023a_mask_sensitivity/tables/) · [固定统计方案](../results/task023a_mask_sensitivity/protocol.json) · [运行命令及角色隔离](../tools/task023a/README.md) · [保管流程](../tools/task023a/custody/CUSTODY.md)。','',
        '两种掩膜除真值转换外，其余身份、预测、阈值与度量固定。结果仅用于解释已见数据上相对效果对标注尺度的敏感程度，不是新的盲测，不替代外部验证。原 #71 标签准备 1/1，formal score 0/1，维持 PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH。P 保留；未追加作者基线、未启动 ViT-B/E3；原 PR #73 草稿等待独立验收，不自动合并。',''])
    return '\n'.join(out)
if __name__=='__main__':
    d=Path(sys.argv[1]);p=Path(sys.argv[2])
    with p.open('x',encoding='utf-8',newline='\n') as w:w.write(build(d)+'\n')
