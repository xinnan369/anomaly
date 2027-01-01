"""Offline reconstruction from fixed public tables; place verification intermediates outside the repository."""
from pathlib import Path
import argparse,os,subprocess,sys,tempfile
R=Path(__file__).resolve().parents[2];T=R/'tools/task025d'
def main():
 p=argparse.ArgumentParser();p.add_argument('--scratch',type=Path,help='optional retained scratch directory, outside the repository');a=p.parse_args()
 session=None
 if a.scratch is None:session=tempfile.TemporaryDirectory(prefix='task025d-audit-')
 dst=a.scratch.resolve() if a.scratch else Path(session.name)
 if dst==R or R in dst.parents:sys.exit('Choose scratch outside repository.')
 dst.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
 def run(*args):subprocess.run([sys.executable,'-B',*map(str,args)],cwd=R,env=env,check=True)
 for f in ['historical_figures.py','historical_cost.py','reconcile.py','direction_plot.py','trace.py']:run(T/f)
 # Whitespace is equivalent in SVG path data; normalize Matplotlib line tails for Git.
 for svg in (R/'paper/task025d/figures').glob('*.svg'):
  svg.write_text('\n'.join(x.rstrip() for x in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
 run('-m','unittest','discover','-s','tests','-p','test_task025d.py','-v')
 run(R/'paper/task025d/build.py','--workdir',dst/'build')
 run(T/'check_pdf.py','--build',dst/'build','--render',dst/'render')
 if session:session.cleanup()
if __name__=='__main__':main()
