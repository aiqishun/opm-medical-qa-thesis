# Thesis manuscript (LaTeX)

[Read the 79-page Overleaf draft dated 17 December 2026](thesis-draft-2026-12-17.pdf).
It covers the 28-question BM25 evaluation and includes the five OPCloud
images in [figures/](figures/). Figure 3.1 is drawn with TikZ in Chapter 3.
The cover still has placeholders, and the acknowledgments remain to be written.

## Source and PDF

The PDF is the original Overleaf export (pdfTeX, TeX Live 2026).
Its SHA-256 is `231b200aa33557587896a4b37754eea78dac6feaf43d3232dcdc97ae90bbabb4`.

The source combines the 3 December abstract and Chapter 6 with the
4 December revisions to Chapters 1–5, 7 and 8, the bibliography and figures.
The revised abstract passage and the last-round analysis in Section 6.4
were restored from the PDF. The five JPEGs match the embedded files byte for
byte. The [experiment report](../experiments/scores/test_v1/report.md)
and [evaluation protocol](../docs/test_phase.md) accompany this draft.

## Checks for the next revision

- Tables 6.4 and 6.6 also compare C2 with C3 directly. This extra comparison
  uses the same questions and bootstrap seed as the three pairs in the
  archived report.
- In Section 6.6, the text below Table 6.10 says the judge was stricter on
  four items. The [three-class confusion matrix](../experiments/scores/test_v1/manual_agreement.md)
  and the 136 item labels give 120 agreements, 11 more lenient judgments and
  five stricter judgments. The source and PDF here preserve the draft wording.

## Build

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Use pdfLaTeX with CJK for the Japanese cover, newtx for text and math,
and IEEEtran for the bibliography. The local build writes `main.pdf`,
leaving the dated export intact. Other engines can change the fonts and
pagination.

## Files

| File | Content |
| --- | --- |
| `main.tex` | Preamble, cover page fields, front matter, chapter includes |
| `chapters/ch1_introduction.tex` … `ch8_conclusion.tex` | One file per chapter |
| `chapters/abstract.tex`, `chapters/acknowledgments.tex` | Abstract, acknowledgments |
| `ref.bib` | References; `% [CHECK]` entries still need verification |
| `figures/` | Figures used in the thesis |

## Draft conventions

- `\todo{...}` prints a red marker. Before submission, set `\draftfalse`
  in `main.tex` and confirm that no TODO remains (`grep -rn todo chapters`).
- Numbers in the text must come from versioned data/experiment outputs;
  do not prefill results.
