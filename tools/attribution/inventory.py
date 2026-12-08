"""Check that the fixed release's named RGB and annotation files are readable locally."""
import argparse
from tools.comprehensive.resources import MANIFEST
import json
from pathlib import Path
from tools.attribution.analyze import CATEGORIES
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import digest

def main():
    enable_offline()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "initial", "bird", "holdout", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest
    if digest(manifest) != MANIFEST:
        raise ValueError("fixed manifest hash changed")
    source=json.loads(manifest.read_text(encoding="utf-8"))
    result={}
    for i,name in enumerate(CATEGORIES):
     root=args.initial if i<4 else args.bird if name=="Bird" else args.holdout
     files={row[k] for part in ("train","test") for row in source[part][name] for k in ("img_path","mask_path","seg_path") if row.get(k)}
     unavailable=[f for f in sorted(files) if not (root/f).is_file() or (root/f).stat().st_size==0]
     result[name]={"manifest_members":len(files),"missing_or_empty_count":len(unavailable),"examples":unavailable[:10],"official_fields":sorted({key for part in ("train","test") for row in source[part][name] for key in row})}
     print(name, len(files), len(unavailable), flush=True)
    with args.output.open("x",encoding="utf-8") as out: json.dump({"manifest_sha256":digest(manifest),"categories":result},out,indent=2)


if __name__ == "__main__":
    main()
