# Whose Physics Is It Anyway?

This is the editable anonymous research draft. The default ICLR review header comes from the style kit. No submission has been made. The paper contains a detailed AI use statement. Primary human authorship and human verification remain outstanding.

Compile from this directory using pdfLaTeX, BibTeX and latexmk with a current TeX Live distribution. Install the standard Times font support (psnfss), amsmath, amsfonts, bm, graphicx, booktabs, microtype, hyperref and url. In particular, retain the figures and tables subdirectories when uploading to a LaTeX editor.

```console
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The entry file is `main.tex`. The [official ICLR 2027 kit](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip) supplies the unchanged style, bibliography style, bundled support packages and math macros. The main text uses eight pages. Disclosures, references and appendices follow. Edit the included LaTeX tables directly for a standalone build. In the benchmark repository, running tables.py will regenerate their contents from the supplied CSV files.