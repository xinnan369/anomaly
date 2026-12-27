/* Offline TASK-025B planning arithmetic. No file/network/data reads. Run: node check-design.cjs */
"use strict";
const need=(b,m)=>{if(!b) throw new Error(m)};
function zeroUpper(n,alpha=.05){return -Math.expm1(Math.log(alpha)/n)}
function binomLowerTail(n,x,p){let term=(1-p)**n,tot=term;
  for(let k=1;k<=x;k++){term*=((n-k+1)/k)*(p/(1-p));tot+=term}return tot}
function exactMin(p,x,alpha=.05){for(let n=x+1;n<1e5;n++){
  if(binomLowerTail(n,x,p)<=alpha) return n;} throw Error("range")}
const budgets=[4,6,8].map(L=>({L,query_per_item_view:{A:L,B:2*L,R:2*L,C:2*L,Full:4*L},
  pilot_frames_400_items_one_view:L*400,pilot_raw_GiB_gray8:L*400*2048**2/2**30,
  pilot_raw_GiB_rgb8:3*L*400*2048**2/2**30}));
const min_zero_fp_95=[],min_nonzero_fp_95=[];
for(const k of [1,2,3,4,5])for(const p of [.05,.01]){
  const a=.05/k,n=Math.ceil(Math.log(a)/Math.log1p(-p));
  need(n===exactMin(p,0,a),"closed form / direct binomial mismatch");
  need(zeroUpper(n,a)<=p && zeroUpper(n-1,a)>p,"minimality mismatch");
  min_zero_fp_95.push({tested_categories_k:k,fpr_ceiling:p,independent_test_normals_per_claim:n});
}
for(const p of [.05,.01])for(const observed_fp of [0,1,2])
  min_nonzero_fp_95.push({fpr_ceiling:p,observed_fp,n_min_single_claim:exactMin(p,observed_fp)});
const small_n=[19,25,38,100].map(n=>({n,one_sided_95_upper_after_zero_fp:zeroUpper(n),
  fpr_grid_step:1/n}));
need(budgets[1].query_per_item_view.C===12&&budgets[1].query_per_item_view.Full===24,"phase budget");
need(exactMin(.01,1)===473 && exactMin(.05,1)===93,"positive counts");
need(Math.abs(zeroUpper(19)-.1458685033122434)<1e-12,"CSEM bound");
const report={kind:"DESIGN_ARITHMETIC_ONLY_NO_OBSERVED_FPR",budgets,min_zero_fp_95,min_nonzero_fp_95,small_n};
console.log(JSON.stringify(report,null,2));
