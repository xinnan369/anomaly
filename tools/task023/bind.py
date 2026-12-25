"""Make the bind-only receipt after the immutable producer commit; no real data or state."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from .common import ART,CFG,CL,ROOT,git,require,save

def expected(producer):
    require(git('rev-parse',producer+'^') == CFG['parent'] and git('branch','--show-current')==CFG['branch'],
            'producer must be a direct child of the fixed parent on the TASK-023 branch')
    # Bind all local implementation, every test and the science protocol. Bind the complete
    # historical helper source tree by Git tree id rather than guessing transitive Python imports.
    p=set(git('ls-tree','-r','--name-only',producer,'--','tools/task023','tests/task023',
              'instructions/TASK-023.md','results/backbones_baselines/protocol.json',
              'results/backbones_baselines/asset-plan.json','results/backbones_baselines/sources.md').splitlines())
    p.update(['results/multi_illumination_residual/'+k+'-binding.csv' for k in ['fit','calibration','development','test']])
    p.add('results/multi_illumination_residual/assignments.csv')
    p.update('results/complementary_phases/normal-v1/fit/'+c+'.json' for c in CL)
    trees={k:git('rev-parse',producer+':'+k) for k in ['tools/attribution','vicad_syn','vicad_refinement']}
    def blob(f):
        h=subprocess.check_output(['git','show',producer+':'+f],cwd=ROOT)
        return hashlib.sha256(h).hexdigest()
    return dict(schema='task023-producer-v1',parent=CFG['parent'],producer_commit_sha=producer,
                issue='https://github.com/xinnan369/anomaly/issues/71',frozen_before_new_test_access=True,
                raw_evaluation_attempts=0,sha256={k:blob(k) for k in sorted(p)},historical_tree_ids=trees)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('producer')
    parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    rec=expected(git('rev-parse',args.producer));f=ART/'producer.json'
    if args.verify:
        from .common import frozen_source,load
        require(frozen_source()==rec['producer_commit_sha'] and rec==load(f),'producer receipt differs')
        print('PRODUCER_VERIFIED',rec['producer_commit_sha'],len(rec['sha256']),len(rec['historical_tree_ids']))
    else:
        save(f,rec)

if __name__=='__main__':main()
