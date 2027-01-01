# Complementary patch phases for budgeted multi-illumination defect localization

[Read the 18-page English manuscript](main.pdf) · [中文逐页审阅说明](AUTHOR_REVIEW_ZH.md) · [Evidence and check results](../../results/task025d/README.md) · [Technical delivery report](../../reports/TASK-025D-PAPER.md)

The manuscript, its supplement and bibliography are a single PDF. Its claims concern a fixed digital sampling budget, measured laboratory costs and the gap between full-map error, defect ranking and whole-part alerts. It is a manuscript for author review, not a submitted or accepted journal paper.

## Offline build

From the repository root, with its tracked aggregate inputs available:

~~~text
python -B tools/task025d/rebuild.py --scratch ../task025d-check
~~~

No image, GPU, model or online dependency installation is used. Set up the existing CPU dependencies first: Python, NumPy, pandas, Matplotlib, Pillow, pypdf, pdflatex, BibTeX and Poppler's pdftoppm. The check directory must be outside the checkout. It holds the intermediate TeX files, build logs and the 18 rendered pages locally. The published PDF has embedded fonts and its figures are vector graphics. The manuscript-specific build uses four offline passes (pdflatex / bibtex / pdflatex / pdflatex).

- To typeset only: **python -B paper/task025d/build.py --workdir ../task025d-build**.
- **main.tex** includes the sections, supplement and numbered references; **references.bib** contains 40 unchanged R2 works and one versioned dataset.
- **figures/** has eight vector figure pairs (PDF and editable SVG); file numbers are stable assets, not typeset figure numbers. For example, fig08_lamp_groups is printed as Fig. 3 because it appears immediately after the primary transfer results.
- **tables/** contains two new generated tables and the seven R2 numeric fragments (four optional class-wise fragments provide figure-level detail).
- **results/task025d/main-results.csv** retains full-precision category means, contrasts, both interval types, orientation and decisions; the plots and paper round only for display. No private/bootstrap-level results are needed to rebuild the delivered summaries.

For repository-byte integrity run **python -B tools/task025d/manifest.py --verify HEAD** on the submitted branch. Do not apply the check to a later branch with additional unrelated changes. The restricted source material, source imagery and author-only documents are not part of this release.
