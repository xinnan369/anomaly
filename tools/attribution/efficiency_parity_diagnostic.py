"""TASK-021 fixed Bird view-0 diagnostic; explicitly not a timing or gate entry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .efficiency_assets import Assets
from . import efficiency_runtime as rt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo','rgb','inputs','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("refusing to overwrite diagnostic")
    a = Assets(args.repo,args.rgb,args.inputs)
    net = rt.load_model(a.model_binding())
    c,j = 'Bird',0
    root = a.rgb_root(c)
    bank_cpu = rt.fit_bank(net,root,a.rows('fit',c),j,(tuple(range(10)),(),(),()),[])[0]
    bank = rt.unit(bank_cpu.cuda())
    xs = [rt.read_rgb(root,z[:10]) for z in a.rows('development',c)[:2]]
    solo = rt.encode(net,xs[0],0,[])
    pair = rt.encode(net,torch.cat(xs),0,[])
    arc_a,_,arc_maps = a.archive_first('development',c)
    variants = {}
    for label,z in (
        ('solo_forward_solo_match',solo),
        ('pair_forward_solo_match',pair[:10]),
        ('pair_forward_pair_match',pair),
        ('solo_first_pair_match',torch.cat([solo,pair[10:]])),
    ):
        d,avg = rt.match(rt.unit(z).view(-1,10,32,32,768),bank,a.gammas(c,j)[0])
        variants[label] = dict(lamp=float(np.max(np.abs(d[0]-arc_maps[j][0]))),
                               grid=float(np.max(np.abs(avg[0]-arc_a[j]))))
    expected = a._design(c)[j]['bank'][0]['sha256']
    digest = hashlib.sha256(bank_cpu.numpy().tobytes()).hexdigest()
    out = dict(purpose='independent_diagnostic_not_gate_or_timing',category=c,view=j,
               variants=variants,reference_fp16_digest_matches=digest==expected,
               gamma_abs_error=abs(rt.gamma(bank)-a.gammas(c,j)[0]),
               first_feature_fp16_changed=int((solo!=pair[:10]).sum().cpu()),
               first_feature_fp16_max=float((solo-pair[:10]).abs().max().cpu()))
    with args.out.open('x',encoding='utf-8') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
