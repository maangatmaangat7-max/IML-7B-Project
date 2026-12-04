# Final Project — Part 5: integration, report and viva material

- `Final Report - Predicting Student Dropout and Academic Success.pdf` — the 9-page written report (introduction, dataset and preprocessing, methods, results, discussion, conclusion, references), including the **deployment/monitoring note** (Section 5.2) and the **responsible-use and limitations statement** (Section 5.3).
- `Final Integrated Notebook.ipynb` — the four executed part notebooks concatenated in order with their outputs preserved, plus an introduction cell. It has **not** been re-executed as a single kernel session; the per-part notebooks in `assignment 1/` … `assignment 4/` are the authoritative executed versions and each runs on its own.
- `build_final_report.py` — regenerates the report PDF (figures are read from the executed notebooks).
- `build_final_notebook.py` — regenerates the integrated notebook from the part notebooks.
- `Final Presentation - Predicting Student Dropout.pptx` — the 14-slide group presentation (about 12 minutes). Every slide has a transition and on-click entrance animations; speaker notes carry the script, timings and a suggested split between two speakers.
- `Viva Preparation.md` — the questions the brief says the viva may ask, with short answers and the numbers behind them.
- `build_final_slides.py` — regenerates the presentation (figures come from the executed Part 4 notebook; needs `python-pptx`).

```bash
pip install -r "assignment 4/requirements.txt" python-pptx
cd "Final Project"
python build_final_notebook.py
python build_final_report.py
python build_final_slides.py
```

## Presenting

The deck is built for a 10-12 minute slot: animations are on click so the speaker controls the pace, and each slide's speaker notes (Notes view) give the timing. The viva follows the presentation; see `Viva Preparation.md`. Every member should be able to explain any part of the pipeline.
