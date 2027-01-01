"""Offline paper build. Requires existing pdflatex and bibtex; no package installation."""
from pathlib import Path
import os, shutil, subprocess, tempfile, argparse, sys
HERE = Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument("--workdir", type=Path, help="leave build logs and intermediate outputs here")
op=ap.parse_args()
if op.workdir:
    build=op.workdir.resolve(); build.mkdir(parents=True, exist_ok=True)
else:
    session=tempfile.TemporaryDirectory(prefix="task025d_"); build=Path(session.name)
if build==HERE or HERE in build.parents:
    sys.exit("Select an intermediate directory outside the source tree.")
for pat in ["main.tex","references.bib","sections/**/*.tex","tables/**/*.tex","figures/*.pdf"]:
    for f in HERE.glob(pat):
        if f.is_file():
            target=build/f.relative_to(HERE);target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f,target)
engine = shutil.which("pdflatex")
bib = shutil.which("bibtex")
if not engine or not bib: sys.exit("Install/configure the build tools separately; this script will not download them.")
env=dict(os.environ);env.update(MIKTEX_ENABLE_INSTALLER="0", SOURCE_DATE_EPOCH="1798761600", FORCE_SOURCE_DATE="1", PYTHONDONTWRITEBYTECODE="1")
version=subprocess.run([engine,"--version"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,check=True).stdout.decode(errors="replace")
cmd=[engine]+(["--disable-installer"] if "miktex" in version.lower() else [])+["-no-shell-escape","-interaction=nonstopmode","-halt-on-error","main.tex"]
for ix, call in enumerate([cmd,[bib,"main"],cmd,cmd],1):
    p=subprocess.run(call,cwd=build,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (build/("step-%d.log"%ix)).write_bytes(p.stdout)
    if p.returncode:
        sys.exit("Stage %d failed:\n%s"%(ix,p.stdout.decode(errors='replace')[-3800:]))
log=(build/"main.log").read_text(encoding="utf-8",errors="replace")
if any(x in log for x in ("undefined references","There were undefined citations","Overfull \\hbox","Overfull \\vbox")):
    sys.exit("Unresolved reference or overfull box in final main.log.")
if "Warning--" in (build/"main.blg").read_text(errors="replace"):
    sys.exit("BibTeX warning in main.blg")
shutil.copyfile(build/"main.pdf",HERE/"main.pdf")
print("Offline build passed:",HERE/"main.pdf",(HERE/"main.pdf").stat().st_size,"bytes")
