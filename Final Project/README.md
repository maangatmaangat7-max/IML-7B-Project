# Final Project — Part 5: integration, report and viva material

- `Final Report - Predicting Student Dropout and Academic Success.pdf` — the 9-page written report (introduction, dataset and preprocessing, methods, results, discussion, conclusion, references), including the **deployment/monitoring note** (Section 5.2) and the **responsible-use and limitations statement** (Section 5.3).
- `Final Integrated Notebook.ipynb` — the four executed part notebooks concatenated in order with their outputs preserved, plus an introduction cell. It has **not** been re-executed as a single kernel session; the per-part notebooks in `assignment 1/` … `assignment 4/` are the authoritative executed versions and each runs on its own.
- `build_final_report.py` — regenerates the report PDF (figures are read from the executed notebooks).
- `build_final_notebook.py` — regenerates the integrated notebook from the part notebooks.

```bash
pip install -r "assignment 4/requirements.txt"
cd "Final Project"
python build_final_notebook.py
python build_final_report.py
```

## Still to do by the group

The brief also asks for a 10-12 minute group presentation and a viva in Week 16; those are not part of this folder. Every member should be able to explain any part of the pipeline.
