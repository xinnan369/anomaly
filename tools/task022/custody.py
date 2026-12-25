"""Formal payload-custody checks. RGB and scoring-only label payloads are staged separately."""
import re
from pathlib import Path
from . import io
from .design import CLASSES,require
SUFFIXES=("metadata.yaml","mask.png","bumps_mask.png","dents_mask.png","colors_mask.png","normals_mask.png")
HEX=re.compile(r"[0-9a-f]{64}")
def base(obj,root,state,normal,r,code,role):
    require(obj.get("role")==role and obj.get("code")==code and obj.get("normal_sha256")==r["normal_sha256"]
            and obj.get("dataset_path_digest")==io.state_id(root)==normal["dataset_path_digest"]
            and obj.get("state_id")==io.state_id(state)==normal["state_id"]
            and obj.get("release_digest")==normal["release_digest"] and obj.get("archive_sha_matches")==10
            and set(obj.get("classes",{}))==set(CLASSES),"payload custody binding mismatch")
def exact_names(root,c,expected):
    folder=io.rawdir(root,c,"test_public")
    require({p.name for p in folder.iterdir()}==expected,"unexpected or absent payload in role directory")
def rgb_guard(root,state,normal,r,code,allow_labels=False):
    obj=io.read(state/"rgb-custody.json");base(obj,root,state,normal,r,code,"PUBLIC_RGB_ONLY")
    require(obj.get("normal_identity_check_count")==11000 and obj.get("public_items")==500
            and obj.get("rgb_count")==3000 and obj.get("label_payloads_extracted")==0
            and obj.get("private_payloads_extracted")==0,"incomplete RGB custody")
    require(allow_labels or not (state/"label-custody-started.json").exists(),"scoring custody already started; no prediction reopening")
    reg=set(normal["identity_fingerprints"])
    for c,rows in obj["classes"].items():
        require(len(rows)==50 and len(set(map(int,rows)))==50,"RGB custody identity count")
        for sid,rec in rows.items():
            require(sid.isascii() and sid.isdigit() and len(rec["light_sha256"])==6 and all(HEX.fullmatch(h) for h in rec["light_sha256"])
                    and len(rec["shape"])==2 and min(rec["shape"])>=224,"invalid RGB custody row")
            io.add_identity(reg,rec["light_sha256"])
        if not allow_labels:exact_names(root,c,{f"{s}_image_{i}.png" for s in rows for i in range(6)})
    return obj
def label_guard(root,state,normal,r,code,complete,sealed):
    rgb=rgb_guard(root,state,normal,r,code,True)
    obj=io.read(state/"label-custody.json");base(obj,root,state,normal,r,code,"SCORING_LABELS_AFTER_ALL_SEALS")
    require(obj.get("complete_prediction_sha256")==io.sha(state/"public-prediction"/"complete.json")
            and obj.get("rgb_custody_sha256")==io.sha(state/"rgb-custody.json") and complete["public_items"]==500
            and len(sealed)==10 and obj.get("public_items")==500 and obj.get("label_member_count")==3000
            and obj.get("private_payloads_extracted")==0,"scoring custody proof mismatch")
    for c,rows in obj["classes"].items():
        expected=rgb["classes"][c]
        require(set(rows)==set(expected)=={r["sid"] for r in sealed[c]["rows"]},"label identity differs from sealed RGB")
        for s,hs in rows.items():
            require(set(hs)==set(SUFFIXES) and all(HEX.fullmatch(v) for v in hs.values()),"unexpected score-only label member")
        for row in sealed[c]["rows"]:
            req=expected[row["sid"]]
            require(row["rgb_sha256"]==req["light_sha256"] and row["shape"]==req["shape"],"sealed RGB differs from custody")
        exact_names(root,c,{f"{s}_image_{i}.png" for s in rows for i in range(6)}|{f"{s}_{q}" for s in rows for q in SUFFIXES})
    return obj
