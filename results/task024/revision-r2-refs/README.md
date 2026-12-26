# Task 024 R2: 40 cited publications

This is a literature and framing revision of [R1](https://github.com/xinnan369/anomaly/tree/c4aa3368fa756b19ad87ec2d5a7ca87dac1218b1/paper/task024). No new tests, training, timings or dataset reads were needed. The same [public manuscript](../../../paper/task024/main.pdf) now cites **40 distinct formally published works**. The original 25 BibTeX entries remain intact. Alphabetical BibTeX numbering was regenerated, not hand edited.

## What was added and why

All 15 additions are in the inclusive 2024–2026 calendar window. Seven are journal papers: three in *Pattern Recognition* and one each in IEEE *Transactions on Multimedia*, *Transactions on Industrial Informatics*, *Transactions on Instrumentation and Measurement*, and *Transactions on Cybernetics*. Eight are conference papers: three CVPR, two ICLR, one ICCV, one ECCV, and one BMVC. The CVPR and ICCV additions are from the main proceedings, not workshops. Nan et al. is an IEEE journal Early Access article, not a preprint; the entry does not invent a volume or issue number.

| Part of the manuscript | What the new sources document | Distinction retained |
|---|---|---|
| Introduction and multi-condition inspection | Physical multispectral lighting for cast steel; breadth of product categories; RGB/geometry acquisition; correlation across camera views; CPMAD's RGB/normal experiment on Eyecandies. | The proposed schedule changes digital patch origins, not the camera, lamp, sensor modality, or underlying object. |
| Normal references and scoring | Contamination-aware weights, one-shot matching, query-dependent prototype refinement, and learned projections of frozen features. | Other methods modify the reference representation or score; their published scores are not substitutes for same-protocol predictions. |
| Spatial sampling | Coordinate-guided feature upsampling and the relation between spatial artifacts and positional embeddings. | Aligned scalar scores are averaged here; an upsampler is neither trained nor evaluated, and artifact removal is not claimed. |
| Evaluation and limitations | Per-image recall under low normal-image false-positive rates, separate speed/memory evaluation, and a formal method for risk control. | AUPIMO and conformal risk control were **not** run. Bank file size is not peak memory; the measured specimen-alarm proportion is not a production guarantee. |

## Recency and publication verification

**34/40 (85%)** were formally published in 2024–2026: 19 retained plus all 15 additions. The other six are retained intentionally: Hammersley & Morton (antithetic variates), Long et al. (shift-and-stitch), Honzátko et al. (multiple-light defect segmentation), Bai (matched-pair design), Roth et al. (PatchCore), and Bonfiglioli et al. (the Eyecandies dataset, ACCV 2022 proceedings published in 2023). Deleting them would remove a methodological origin, a close precedent, or the source of evaluated data.

- [15 new sources: metadata, publisher/official proceedings URLs, precise claim, and limit](new-sources.csv). For 12 DOI-bearing records the bibliographic identity, authors, and pagination/article locator were cross-checked against publisher-deposited Crossref metadata. IEEE pagination is used when the CVF mirror numbers pages differently. For 2 ICLR papers, final authors and pages were checked against the official proceedings BibTeX. BMVC uses its official paper identifier. No arXiv DOI is represented as a proceedings DOI.
- [All 40, in the printed order](citation-index.tsv). The 25 retained sources were already audited in [the original literature review](../literature/); verification of the new 15 is additive.
- [Current mechanical QA](qa.json): 40/40 cited and emitted by BibTeX; no unresolved references or overfull boxes; the original results, methods, seven figure pairs, and table source files match the R1 Git objects. The same blinded/seen/supplementary split, scores and timing qualifiers remain intact.

Only publication metadata and interpretive context were added. The public package contains no raw images, private qualitative plates or specimen-level predictions. No specimen material is required to audit the bibliography.

[Independent read-only R2 review](independent-review.md) covers the delivered PDF, citation placement and source interpretation. A pagination-only removal of a forced break before the appendix avoids a nearly empty interior page; scientific content and the order of sections are unchanged.
