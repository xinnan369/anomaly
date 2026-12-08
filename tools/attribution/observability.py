"""Measure original-image proxies and saved score margins within one view."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr

from tools.attribution.analyze import CATEGORIES, csv_write, verified_array
from tools.attribution.mechanism import CONFIG, PROTOCOL, SEED, ci
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import MANIFEST, REPO
from vicad_syn.data.manifest import LIGHTS, groups
from vicad_syn.experiment import check, digest, read_json, write_json

SETTINGS = ("B2", "B3", "B4")


def masks(dataset, group):
    names = {record["mask_path"] for record in group.records}
    if len(names) != 1 or not next(iter(names)):
        return None
    path = dataset / names.pop()
    with Image.open(path) as image:
        roi = np.asarray(image.convert("L")) > 0
    axis = np.arange(-8, 9)
    disk = axis[:, None]**2 + axis[None, :]**2 <= 64
    ring = binary_dilation(roi, structure=disk) & ~roi
    if roi.any() and ring.any():
        return roi, ring, path
    return None


def patch_weights(mask):
    image = Image.fromarray(mask.astype(np.float32))
    return np.asarray(image.resize((16, 16), Image.Resampling.BOX))


def image_proxy(path, roi, ring):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    check(pixels.shape[:2] == roi.shape, "image and ROI shapes differ")
    inside, outside = pixels[roi] / 255., pixels[ring] / 255.
    luminance = np.array([.2126, .7152, .0722])
    first, second = inside @ luminance, outside @ luminance
    fg, bg = np.median(first), np.median(second)
    return {"brightness_contrast": abs(fg - bg),
            "red_green_contrast": abs(np.median(inside[:,0]-inside[:,1]) - np.median(outside[:,0]-outside[:,1])),
            "blue_green_contrast": abs(np.median(inside[:,2]-inside[:,1]) - np.median(outside[:,2]-outside[:,1])),
            "foreground_brightness": fg, "background_brightness": bg,
            "saturation": (inside.max(axis=1) >= .99).mean(), "ring_noise_mad": np.median(np.abs(second-bg))}


def selected(category, test, dataset):
    candidates = defaultdict(list)
    normals = defaultdict(list)
    for index, group in enumerate(test):
        if group.records[0]["object_anomaly"]:
            candidates[group.identity].append(index)
        else:
            normals[group.view].append(index)
    key = lambda identity: sha256(f"{SEED}:{identity}".encode()).digest()
    used = set()
    for identity in sorted(candidates, key=key):
        for index in candidates[identity]:
            group = test[index]
            regions = masks(dataset, group)
            if regions is None:
                continue
            roi, _, _ = regions
            choices = sorted(normals[group.view], key=lambda i: key(test[i].identity))
            for other in choices:
                if test[other].identity in used:
                    continue
                with Image.open(dataset / test[other].paths[0]) as image:
                    if image.size != roi.shape[::-1]:
                        continue
                used.add(test[other].identity)
                yield index, other, regions
                break
            else:
                continue
            break


def measure(category, manifest, args):
    test = groups(manifest["test"][category], category)
    root = args.initial if category in CATEGORIES[:4] else args.bird if category == "Bird" else args.holdout
    folder = args.ablation / category / "seed-42"
    proof = read_json(folder / "ablation.json")
    arrays = {}
    for method in SETTINGS:
        name = "patch-contributions.npy"
        record = proof["settings"][method]["fused_and_patch_inputs"][name]
        array = verified_array(folder / method / name, record)
        check(array.shape == (len(test),10,256), "patch index differs")
        arrays[method] = array.reshape(-1,10,16,16)
    lights, pairs, files = [], [], {}
    for positive, normal, regions in selected(category, test, root):
        roi, ring, mask_path = regions
        weights, background = patch_weights(roi), patch_weights(ring)
        check(weights.any() and background.any(), "empty diagnostic patch region")
        for index, cohort in ((positive, "defect"), (normal, "normal_pseudo")):
            group = test[index]
            one = []
            for j, path in enumerate(group.paths):
                file = root / path
                files[path] = digest(file)
                record = {"category": category, "cohort": cohort, "object": group.identity, "view": group.view,
                          "light": LIGHTS[j], "defect_or_pseudo_area_fraction": roi.mean(),
                          "patch_occupancy": int(np.count_nonzero(weights)), "width": roi.shape[1], "height": roi.shape[0],
                          **image_proxy(file, roi, ring)}
                for method, data in arrays.items():
                    response = data[index,j]
                    neighbor = float(np.average(response, weights=background))
                    record[f"{method}_ring"] = neighbor
                    record[f"{method}_margin"] = float(np.average(response, weights=weights))-neighbor
                one.append(record)
            lights.extend(one)
            margin = np.array([row["B4_margin"] for row in one])
            proxy = np.array([row["brightness_contrast"] for row in one])
            correlation = spearmanr(margin, proxy).statistic if np.ptp(margin) and np.ptp(proxy) else None
            positive_lights = int((margin > 0).sum())
            pairs.append({"category": category, "object": group.identity, "view": group.view, "cohort": cohort,
                          "B4_positive_lights": positive_lights, "B4_mean_margin": margin.mean(),
                          "B4_max_margin": margin.max(), "rho": correlation,
                          "sparse_lost": int(1 <= positive_lights <= 3 and margin.mean() <= 0)})
        files[mask_path.relative_to(root).as_posix()] = digest(mask_path)
        if len(pairs) == 16:
            break
    return lights, pairs, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "initial", "bird", "holdout", "ablation", "output"):
        parser.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO) and digest(args.manifest) == MANIFEST
          and read_json(CONFIG)["protocol_sha256"] == digest(PROTOCOL), "invalid frozen inputs")
    manifest = read_json(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    details, cases, bounds, hashes = [], [], [], {}
    for category in CATEGORIES:
        started = perf_counter()
        light, sample, files = measure(category, manifest, args)
        details.extend(light)
        cases.extend(sample)
        selected_rows = [row for row in sample if row["cohort"] == "defect"]
        rho = [row["rho"] for row in selected_rows if row["rho"] is not None]
        rate = ci([row["sparse_lost"] for row in selected_rows])
        correlation = ci(rho)
        bounds.append({"category": category, "defect_objects": len(selected_rows), "valid_rho": len(rho),
                       **dict(zip(("sparse_loss", "loss_low", "loss_high"), rate, strict=True)),
                       **dict(zip(("rho", "rho_low", "rho_high"), correlation, strict=True)),
                       "elapsed_seconds": perf_counter()-started})
        hashes[category] = files
        print(category, len(selected_rows), flush=True)
    csv_write(args.output / "light-details.csv", details)
    csv_write(args.output / "cases.csv", cases)
    csv_write(args.output / "bounds.csv", bounds)
    write_json(args.output / "image-hashes.json", hashes)


if __name__ == "__main__":
    main()
