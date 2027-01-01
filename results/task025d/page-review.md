# PDF preflight and actual page review

Final file: **675,631 bytes**, SHA-256 **db417cd6f9c90de0220cab29d1581885f5e9f1bbe0a24b971958139541405475**. The [machine record](pdf-check.json) includes 18 individual page hashes, box sizes, extracted text sizes, referenced labels and log advisories. Poppler rasterized all A4 pages at 110 dpi; all have text and interior ink. The 18 numbered pages were reviewed as rendered (contact sheets and enlarged technical pages), not inferred from a successful compilation. The final polish affected only p4, p10 and p17 by raster hash; these three pages were inspected again at full raster size. The other 15 rendering hashes matched the reviewed proof. A second reviewer independently checked the SHA and all page images of the proof, then confirmed the three changed pages against this final file. The final file contains no cropped panels, unresolved question marks, empty pages, overflowing TeX boxes or missing bibliography items.

|Page|What was checked in the rendered layout|
|---|---|
|1|Title fits, author placeholder visible, abstract distinguishes historical success from CSEM failure; keywords and the opening section fit.|
|2|Continuation of the introduction and four related-work paragraphs; no heading overlaps or stranded reference numbers.|
|3|Formula (1) distinguishes mean and interaction; Eq. (2) fits its expectation and summation; implementation list starts cleanly.|
|4|Continuation of step 3 explicitly identifies the full-map target. Four-panel phase geometry shows four symbols, grids and the selected-key chain; no edge clipping.|
|5|Mask semantics, six-light snapshot, external data and arm definitions are separate paragraphs; inequalities and lamp counts legible.|
|6|Two interval families, unit of resampling, D0/D3 definitions and external AP text; symbols and percentages render correctly.|
|7|Table 1 fits both aligned subtables. In the external rows both final decisions are No; figure 2 is explicitly the four historical settings.|
|8|Figure 3 shows all nine labels, the zero line, a highlighted six-lamp rotation 0 and two AP comparators; inset markers and units distinguish AP% and pp.|
|9|Historical mechanism figure and measured-cost figure have separate captions, aligned panels and readable keys.|
|10|Table-free cost text distinguishes P95, disk storage and allocated/reserved device memory; group-sensitivity/stage figure 6 is intact; Holder statement now says three M²AD analyses.|
|11|Class-level Fig. 7 is intact, including negative classes; transition to thresholded alarms fits below the plot.|
|12|Fig. 8 shows mask and denominator panels; text distinguishes R95 ties, 60 unavailable calibration scores and original external counts.|
|13|Restricted-support baseline table preserves missing entries; discussion text fits and does not outrun the right margin.|
|14|Limitations/negative external result carry through the conclusion; author declarations are placeholders; supplement and table 3 open on the same page.|
|15|Tables 4/5 fit their columns; reproducibility section and evidence chronology retain their subsection labels.|
|16|Supplement ends before bibliography starts; references 1–12 flow inside the page.|
|17|References 13–27; consecutive article and dataset references have distinct author lists and the release DOI is visible.|
|18|References 28–41, including long author lists, close within the margins; no trailing blank page.|

Build sequence: pdflatex, BibTeX, pdflatex twice with package installation and shell escape off. Only the harmless epstopdf advisory about disabled shell escape appeared. No EPS conversion is needed (all figures are PDF). All 41 bibliography keys in the source were cited and emitted once; all 8 figures and 5 tables have resolved labels. Author/affiliation and submission-format choices are intentionally open.
