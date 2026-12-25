"""Prepare de-identified TASK-022 post-hoc delivery; no data, maps or draw payloads opened."""
import argparse,hashlib,json,math
from pathlib import Path
from xml.sax.saxutils import escape
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def emit(p,s):
    with p.open("x",encoding="utf-8",newline="\n") as f:f.write(s)
def pct(x,n=4):return "未定义" if x is None else f"{100*x:.{n}f}%"
def fpp(x,n=4):return "未定义" if x is None else f"{x:+.{n}f}"
def ci(x):return "未定义" if x is None else "["+", ".join(fpp(v,5) for v in x)+"]"
def main():
    a=argparse.ArgumentParser();a.add_argument("--job",type=Path,required=True);a.add_argument("--out",type=Path,required=True);o=a.parse_args()
    j=o.job.resolve(strict=True);src=j/"state"/"score-posthoc-1";out=o.out;out.mkdir(exist_ok=False)
    summary=read(src/"summary.json");ex=read(j/"posthoc-score-exit.json")
    assert ex["exit_code"]==0 and ex["summary_sha256"]==sha((src/"summary.json").read_bytes())
    assert summary["status"]=="POSTHOC_COMPLETE" and summary["original_status"]=="PARTIAL" and summary["cohort"]=={"normal":260,"abnormal":240}
    assert summary["posthoc_scored_classes"]==["ChocolateCookie","GummyBear","Lollipop"] and summary["failures"]=={}
    assert read(src/"original-payloads-reverified.json")["original_score_file_hashes_unchanged"]
    files={"summary.json":src/"summary.json","launch.json":j/"posthoc-score-launch.json","process-exit.json":j/"posthoc-score-exit.json",
           "stdout.txt":j/"posthoc-score.stdout","stderr.txt":j/"posthoc-score.stderr","attempt.json":src/"attempt.json",
           "all-prediction-byte-seals-verified.json":src/"all-prediction-byte-seals-verified.json",
           "original-payloads-reverified.json":src/"original-payloads-reverified.json"}
    for c in summary["posthoc_scored_classes"]:
        for suffix in ("-preflight.json","-started.json","-sealed.json"):files[c+suffix]=src/(c+suffix)
    manifest={}
    for name,source in files.items():
        raw=source.read_bytes();b=raw.replace(b"\r\n",b"\n")
        for forbidden in (b'"sid"',b'"alarm_areas"',b'"rgb_sha256"',b"test_private/data",b"C:\\Users",b"/mnt/c/Users"):
            assert forbidden not in b,("unexpected private content",name)
        with (out/name).open("xb") as f:f.write(b)
        manifest[name]=dict(original_sha256=sha(raw),published_sha256=sha(b),original_bytes=len(raw),published_bytes=len(b),line_endings_only=(raw!=b))
    emit(out/"publication-hash-manifest.json",json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    macro=summary["aggregate_metrics"]["equal_class_macro"];cls=summary["aggregate_metrics"]["by_class"];main=summary["main"];con=main["contrasts_pp"]
    lines=["# TASK-022 · Eyecandies 同一固定快照事后补评结果", "",
      "**结论：原冻结 #70 仍为 PARTIAL，保留 P；经负责人委托的独立验收后，在同一已见固定快照的事后补评中，10/10 类完成，两项原有数值科学判据均 PASS。不能视作重新获得盲测、原预登记正式通过、真实工业验证或实测 2 倍加速。**","",
      "[原 Issue #70](https://github.com/xinnan369/anomaly/issues/70) · [原 PR #72](https://github.com/xinnan369/anomaly/pull/72) · [原 PARTIAL 报告](TASK-022-FORMAL-EYECANDIES-RESULTS.md) · [独立验收补评授权](https://github.com/xinnan369/anomaly/pull/72#issuecomment-8057987970) · [新冻结补评协议](../instructions/TASK-022-POSTHOC-SCORING.md) · [全部去敏聚合结果及区间](../results/eyecandies_transfer/posthoc-run/summary.json)", "",
      "## 1. 执行及保管", "",
      "原正式预测 500 件完整封存、12,000 次实际编码；原 7 类 350 件 score 与 10,000 paired draws 的字节及原失败证据不变。仅补评原缺失的 3 类 150 件；从原 500 件封存预测只读计算，预测与原 score 工件在补评前后逐 SHA 验证。原支持集、normal-fit、参考库、阈值、模型、相位分组、读出、指标与统计规则不改；新运行不读取 RGB、不访问 test_private、不重新训练/预测、GPU 编码 0。正式数据原合成域、8 份已固定镜像未独立证明作者字节等价、既往标签暴露未知等来源限制继续适用。数据仅用于获批本地研究，不再分发。","",
      f"北京时间 14:20:34–14:24:20 本机 WSL CPU-only 4 BLAS 线程，进程实际退出码 {ex['exit_code']}，端到端含启动/门控/回查 {ex['duration_seconds']:.3f} s，独立评分入口自身尝试计时 {summary['duration_seconds']:.3f} s；stderr 空。原预测版本 `{summary['prediction_code']}`，经独立静态审查锁定补评新版本 `{summary['code']}`，绑定 SHA `{summary['binding_sha256']}`。旧 42 项回归与新增 7 项纯合成门全 PASS，补评唯一启动与实际退出回执已单独归档。独立预数据审查摘要 SHA `9fae1bf95408d3bb24b7fa57043288dea57a24dc9bfbc953ca44518dc2194bb6` 并非负责人签名。","",
      "| 新补评类别 | 正常/异常 | 已知官方发布快照偏差及实际处理 |","|---|---:|---|",
      "| ChocolateCookie | 25/25 | 2 件异常原合并 mask 比四分项 OR 多 1,354 像素，反向 0；按官方示例使用原发布合并 mask，未改像素 |",
      "| GummyBear | 26/24 | 原 metadata 的正常/异常构成与名义 25/25 不同，四分项并集一致 |",
      "| Lollipop | 34/16 | 同上，四分项并集一致 |","",
      "三类 900 个标签成员逐字节 SHA、几何及已知偏差均精确匹配独立验收限定，不存在额外差异；实际全部 500 件，260 正常/240 异常。其余七类仍为 25/25。不得把本次模型无关的事后修订写成原作者对矛盾的确认。","",
      "## 2. 主要结果（类等权 Macro Pixel AP；差值为百分点）","",
      "| 对照 | 点差 (pp) | 普通 95% 区间 (pp) | Bonferroni 双侧 97.5% (pp) | 正向类 | 判据 |","|---|---:|---:|---:|---:|---|"]
    for k in ("C12-B12","C12-B24","C12-R12","P12-A6"):
        x=con[k];lines.append(f"| {k} | {fpp(x['point'],5)} | {ci(x['ordinary95'])} | {ci(x['adjusted97_5'])} | {x['positive_classes']}/10 | {x.get('gate','描述性')} |")
    lines+=["","C12−B12 达到原 +0.20 pp 尺度、校正下界 >0、7/10 正向；C12−B24 校正下界 >−0.20 pp，达到原非劣界，**不代表两者相等或 C12 胜过 B24**。上述区间使用原 PCG64 seed 420222、原十类固定索引、每类 10,000 次正常/异常整件配对重抽，按实际层内件数重抽；原七类保持原 draws，逐序号合成十类等权宏差。次级 C12−R12 区间跨0，不能证明最优配对比均匀随机符号普遍更好。P12−A6 为描述性对照，不并入两个主对照检验族。","",
      "![两项主对照及校正区间](../results/eyecandies_transfer/posthoc-run/contrasts.svg)","",
      "| 类别 | N/A | A6 | P12 | B12 | R12 | C12 | B24 | C12−B12 (pp) | C12−B24 (pp) | 数据阶段 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    methods=("A6","P12","B12","R12","C12","B24")
    for c,v in cls.items():
        x=v["methods"];n=v["cohort"]["normal"];ab=v["cohort"]["abnormal"];stage="事后补评" if c in summary["posthoc_scored_classes"] else "原封存评分"
        vals=[pct(x[m]["ap_fraction"]) for m in methods];p=fpp(con["C12-B12"]["by_class"][c]["point"]);q=fpp(con["C12-B24"]["by_class"][c]["point"])
        lines.append("| "+" | ".join([c,f"{n}/{ab}",*vals,p,q,stage])+" |")
    lines.append("| **十类等权** | **260/240** | "+" | ".join(f"**{pct(macro[m]['AP']['equal_class_mean'])}**" for m in methods)+f" | **{fpp(con['C12-B12']['point'])}** | **{fpp(con['C12-B24']['point'])}** | **同一已见快照事后合成** |")
    lines+=["","留一类点差范围：C12−B12 "+f"[{min(main['leave_one_class_out_pp']['C12-B12'].values()):+.5f}, {max(main['leave_one_class_out_pp']['C12-B12'].values()):+.5f}] pp，C12−B24 [{min(main['leave_one_class_out_pp']['C12-B24'].values()):+.5f}, {max(main['leave_one_class_out_pp']['C12-B24'].values()):+.5f}] pp；只作队列敏感性，不作为外部验证。CandyCane/Lollipop AP 显著偏低，不删除；ChocolateCookie C12−B12 为负，不隐去。逐类点差/区间、留一类及 8/20 个方向变体全部在聚合 JSON 中。","",
      "## 3. 其他指标与误报代价（类等权，%）","",
      "| 方法 | AUPRO@0.30 | AUPRO@0.05 | 固定阈值召回 | tiny 区域覆盖 | 正常背景 FPR | 异常背景 FPR |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    keys=("AUPRO30","AUPRO05","fixed_recall","tiny_overlap","normal_background_FPR","abnormal_background_FPR")
    for m in methods:lines.append("| "+m+" | "+" | ".join(pct(macro[m][k]["equal_class_mean"]) for k in keys)+" |")
    region={s:0 for s in ("OK","UNDEFINED","BLOCKED_METRIC")}
    zeros=0
    for c in cls.values():
        for v in c["methods"].values():
            region[v["aupro"]["status"]]+=1;zeros+=int("zero_cut_receipt" in v["aupro"])
    lines+=["",f"6 方法 × 10 类共 60 组区域端点：{region['OK']} 有定义、{region['UNDEFINED']} 未定义、{region['BLOCKED_METRIC']} blocked；严格已批准零积分分支 {zeros} 组。正常背景 FPR C12−B12 = {fpp(100*(macro['C12']['normal_background_FPR']['equal_class_mean']-macro['B12']['normal_background_FPR']['equal_class_mean']),5)} pp，异常背景差 = {fpp(100*(macro['C12']['abnormal_background_FPR']['equal_class_mean']-macro['B12']['abnormal_background_FPR']['equal_class_mean']),5)} pp；不能只报告 AP 增益而略去正常误报略升。Tiny 覆盖也并非普遍改善。固定正常校准阈值严格 >，P12/A6 每件报警面积恒等、正常背景风险相同。逐类 TP/FP、各分母、原生与缩放区域/空掩膜/消失区域、首次达到 50/75/90% 召回时 7/14px 邻近 FPR 与实际召回均见去敏 JSON；不将未定义删除。","",
      "## 4. 逼近误差及机制", "",
      "| 统计量 | 比值点估计 | 普通95%区间 |","|---|---:|---:|"]
    for k in ("expected_C/expected_R","mse_C12/mse_B12","mse_C12/mse_R12"):
        x=main["ratios_of_equal_class_means"][k];q=x["ordinary95"]
        lines.append(f"| {k} | {x['point']:.6f} | [{q[0]:.6f}, {q[1]:.6f}] |")
    lines+=["","相对普通 B12，C12 的 B24 像素逼近 MSE 比约 0.337（下降约 66.3%）；相对随机平衡 R12 的实测比约 1.001 且区间跨1。期望 Q 比小于 1，但不可把期望误差或逼近误差直接作为 AP 证据。两项主对照通过并不等于配对机制本身显著优于随机平衡，更不能推断对真实工业品普遍成立。六观测不是六个独立物件/物理灯；12/24 是查询编码预算，不是实测速度倍率。","",
      "## 5. 证据与复核","","原始 PARTIAL 结果及失败记录留在原报告和原 `formal-run/`。本次仅以独立新目录 `posthoc-run/` 发布去敏聚合、实际运行日志、一次性尝试/逐类 SHA 封存回执、预测前后验证回执及源/发布字节摘要。每类单件数据、完整预测、标签、权重、bootstrap individual rows 均仓外保留。","",
      "- [补评入口](../tools/task022_posthoc/recovery.py)、[补评测试](../tools/task022_posthoc/test_recovery.py)、[49项合成测试日志](../results/eyecandies_transfer/posthoc-synthetic-tests.txt)、[补评前绑定](../results/eyecandies_transfer/posthoc-binding.json)。",
      "- [实测启动授权回执](../results/eyecandies_transfer/posthoc-run/launch.json)、[退出回执](../results/eyecandies_transfer/posthoc-run/process-exit.json)、[原预测及旧score重验](../results/eyecandies_transfer/posthoc-run/original-payloads-reverified.json)、[公开文件SHA清单](../results/eyecandies_transfer/posthoc-run/publication-hash-manifest.json)。",
      "- [独立事后聚合审计](../results/eyecandies_transfer/posthoc-run/independent-posthoc-audit.json)，只读旧 7 和新 3 类分层 draw 与聚合工件，不再次评分/预测/读真实标签。","",
      "裁定：保留 P，不额外授权新实验；原冻结 PARTIAL 与同快照事后 PASS 分别解释。原 draft PR 不合并，等待负责人最终处理。",""]
    emit(out/"REPORT.md","\n".join(lines))
    # Simple reproducible vector figure, only from public aggregate values.
    w,h=920,245;x0,x1=225,765;lo,hi=-.30,.70;xp=lambda v:x0+(v-lo)/(hi-lo)*(x1-x0)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#18222d"><text x="22" y="27" font-size="17" font-weight="bold">TASK-022: post-hoc fixed-snapshot Pixel AP contrasts (pp)</text>',
        '<text x="22" y="46" font-size="12" fill="#52606c">Both gates computed on 500 already predicted specimens; original frozen evaluation remains PARTIAL.</text>']
    for i,k in enumerate(("C12-B12","C12-B24")):
        y=83+i*57;v=con[k];q=v["adjusted97_5"];q95=v["ordinary95"];gate=0 if i==0 else -.2
        svg.append(f'<text x="22" y="{y+5}" font-size="15">{k}</text><text x="790" y="{y+5}" font-size="13" font-weight="bold">{escape(v["gate"])}</text>')
        svg.append(f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="#dfe3e6"/><line x1="{xp(gate):.2f}" x2="{xp(gate):.2f}" y1="{y-21}" y2="{y+20}" stroke="#be4747" stroke-dasharray="4 4"/>')
        svg.append(f'<line x1="{xp(q[0]):.2f}" x2="{xp(q[1]):.2f}" y1="{y}" y2="{y}" stroke="#194f77" stroke-width="2"/>')
        for z in q:svg.append(f'<line x1="{xp(z):.2f}" x2="{xp(z):.2f}" y1="{y-6}" y2="{y+6}" stroke="#194f77" stroke-width="2"/>')
        svg.append(f'<line x1="{xp(q95[0]):.2f}" x2="{xp(q95[1]):.2f}" y1="{y}" y2="{y}" stroke="#194f77" stroke-width="6"/><circle cx="{xp(v["point"]):.2f}" cy="{y}" r="5" fill="#e6a138" stroke="#194f77"/>')
    y=177;svg.append(f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="#20252b"/>')
    for t in (-.3,-.2,0,.2,.4,.6,.7):
        x=xp(t);svg.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{y}" y2="{y+5}" stroke="#20252b"/><text x="{x:.2f}" y="{y+20}" font-size="11" text-anchor="middle">{t:+.1f}</text>')
    svg.append('<text x="22" y="225" font-size="11">Thin: Bonferroni 97.5%; thick: ordinary 95%; point: observed; dashed: adjusted lower bound gate.</text></g></svg>\n')
    emit(out/"contrasts.svg","".join(svg))
if __name__=="__main__":main()
