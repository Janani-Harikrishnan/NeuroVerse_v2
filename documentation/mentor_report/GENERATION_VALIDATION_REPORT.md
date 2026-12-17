# NEUROVERSE — Methodology Report & Presentation Validation Report

**Generated:** December 17, 2026  
**Output Directory:** `/home/janani/Projects/Neuroverse/documentation/mentor_report/`  
**Presentation Template Referenced:** `/home/janani/Downloads/1st_Review_PPT(1).pptx` (`2,813,020` bytes, `21` original slides, `12,192,000 × 6,858,000` EMU)

---

## 1. Deliverables Summary

| Deliverable | Path | Size (Bytes) | Format & Scope | Status |
| :--- | :--- | ---: | :--- | :--- |
| Methodology Report (DOCX) | `/home/janani/Projects/Neuroverse/documentation/mentor_report/NEUROVERSE_METHODOLOGY_REPORT.docx` | 4,647,867 | A4 Word document; 4 main sections; 30 tables (11 data + 19 equation tables); 18 figures | **VERIFIED** |
| Methodology Report (PDF) | `/home/janani/Projects/Neuroverse/documentation/mentor_report/NEUROVERSE_METHODOLOGY_REPORT.pdf` | 3,340,560 | LibreOffice Writer export (`24` A4 pages, `595.304 × 841.89 pts`); `0` stray Markdown/LaTeX tokens | **VERIFIED** |
| Presentation Deck (PPTX) | `/home/janani/Projects/Neuroverse/documentation/mentor_report/NEUROVERSE_METHODOLOGY_PRESENTATION.pptx` | 6,727,549 | Template-faithful 16:9 PowerPoint deck (`19` slides, `15` embedded figures, XML-validated & LibreOffice rendered) | **VERIFIED** |
| Supporting Diagrams & Plots | `/home/janani/Projects/Neuroverse/documentation/mentor_report/figures/meth_*` | — | 5 monochrome technical diagrams (`.png` + `.svg`), `meth_fig_training_curves.png`, `meth_fig_qualitative_phase8.png` | **VERIFIED** |

*(Existing archival deliverables in the same folder — `NEUROVERSE_MENTOR_RESEARCH_REPORT.{md,docx,pdf}`, `REFERENCES.md`, `REPORT_VALIDATION.md`, and extracted CSVs in `tables/` — were preserved untouched.)*

---

## 2. Methodology Document Structure & Formatting Verification

### 2.1 Section Compliance (Strictly 4 Main Chapters)
Verified directly via `python-docx` `Heading 1` / `Heading 2` extraction on `NEUROVERSE_METHODOLOGY_REPORT.docx`:
1. **`1. INTRODUCTION`**: `1.1 Research Background`, `1.2 Research Problem`, `1.3 Research Novelty`, `1.4 Research Objectives and Contributions` + Figure 1.
2. **`2. METHODOLOGY`**: `2.1 Overall Experimental Design`, `2.2 Dataset Description`, `2.3 Data Preprocessing`, `2.4 3D U-Net Architecture`, `2.5 Federated Learning Architecture`, `2.6 Baseline Algorithms`, `2.7 Proposed DDPF-Neuro v1`, `2.8 DDPF-Lite`, `2.9 DDPF-Neuro v2 R1`, `2.10 Heterogeneity Scenarios`, `2.11 Phase 8 Track 1 – Zero-Shot External Evaluation`, `2.12 Phase 8 Track 2 – Six-Client Cross-Domain Federated Learning`, `2.13 Phase 8 Track 3 – Personalization`, `2.14 Evaluation Metrics`, `2.15 Statistical Analysis` + Figures 2–6.
3. **`3. RESULTS AND DISCUSSION`**: `3.1 Phase 6 Results`, `3.2 Phase 8 Track 1 – Zero-Shot Results`, `3.3 Phase 8 Track 2 – Six-Client Results`, `3.4 Statistical Results`, `3.5 Phase 8 Track 3 – Heterogeneity Results`, `3.6 Personalization Results`, `3.7 Reliability and Calibration Results`, `3.8 Qualitative Results and Figures`, `3.9 Integrated Discussion` + Figures 7–18.
4. **`4. CONCLUSION`**: Concise research summary, honest methodological boundaries, and unclaimed scope clarity.

No separate chapters for Literature Review, Dataset, Future Scope, Acknowledgements, or References were added.

### 2.2 Typography, Table, Header/Footer, and Page Verification
- **Font Family:** Programmatic audit confirmed `{'Times New Roman'}` across all paragraph runs and table cell runs (`0` non-TNR runs). On Linux PDF export, `fc-match "Times New Roman"` resolves metric-compatibly to `Liberation Serif`.
- **Text Colour:** Programmatic audit confirmed `{'000000'}` (pure black) across every paragraph and table cell run (`0` colored text runs).
- **Tables:** `30` tables total (`11` uncoloured academic data tables + `19` clean mathematical equation frames), `0` empty trailing rows, white cell backgrounds, and thin `#000000` borders.
- **Header & Footer:** `Header = ''`, `Footer static text = ''`, bottom-centred `PAGE` field only (`FTR_PAGE=True`).
- **PDF Integrity:** `24` A4 pages (`595.304 × 841.89 pts`), `pdftotext` scan found `PDF_BAD_TOKENS=[]` (no raw backticks, Markdown `**`, or unrendered LaTeX commands `\frac`, `\sum`, `\theta`), and rendered PDF pages `1, 3, 8, 14, 16, 17, 24` were visually inspected.

### 2.3 Embedded Figures Inventory (`18` Inline Shapes)
- **Figure 1:** `meth_diag1_system_architecture.png` — Overall NEUROVERSE cross-domain FL system architecture.
- **Figure 2:** `meth_diag2_experimental_workflow.png` — Chronological Phase 1–8 workflow separating Phase 6 vs Phase 8.
- **Figure 3:** `meth_diag3_preprocessing_pipeline.png` — NIfTI auditing, `RAS -> LPS` fix, foreground crop, nonzero z-score pipeline.
- **Figure 4:** `step3_preproc_sanity_check.png` — Canonical LPS verification across BraTS-Africa volumes.
- **Figure 5:** `meth_diag4_unet3d_architecture.png` — Shared MONAI 3D U-Net (`InstanceNorm3d`, `12,872,425` params).
- **Figure 6:** `meth_diag5_federated_workflow.png` — Federated training/aggregation/validation/personalization loop & Track 1 frozen zero-shot inference.
- **Figure 7:** `meth_fig_qualitative_phase8.png` — Live RTX 5060 GPU qualitative segmentation comparison across `BraTS2021_00426`, `BraTS-SSA-00080-000` (CRV Glioma), `BraTS-SSA-00110-000` (MEDHUB Glioma), and `BraTS-SSA-00229-000` (MEDHUB OtherNeoplasms) using `seed=42` checkpoints.
- **Figure 8:** `centralized_qualitative_comparison.png` — Phase 3 centralized 3D U-Net vs SegResNet reference comparison.
- **Figure 9:** `meth_fig_training_curves.png` — Actual round-by-round training loss & validation Dice curves (Phase 6 `seed=42` and Phase 8 Track 2 `3-seed` mean±SD).
- **Figures 10–13:** Phase 6 plots (`phase6_scenario_comparison.png`, `phase6_ablation_chart.png`, `phase6_robustness_chart.png`, `phase6_reliability_calibration.png`).
- **Figures 14–18:** Phase 8 plots (`fig1_zero_shot_analysis.png`, `fig2_track2_cross_domain_comparison.png`, `fig3_ddpf_c6_diagnostics.png`, `fig4_track3_heterogeneity_personalization.png`, `fig5_per_centre_clinical_breakdown.png`).

---

## 3. Presentation Verification (`NEUROVERSE_METHODOLOGY_PRESENTATION.pptx`)

- **Template Inheritance:** Cloned directly from `/home/janani/Downloads/1st_Review_PPT(1).pptx` OOXML package, preserving slide masters, layouts (`slideLayout13.xml` title/thank-you, `slideLayout14.xml` burgundy sidebar content layout), Amrita campus seals, `#991346`/`#9B1347` sidebar/footer theme colors, `#C00000` headings, and `Thank You` closing slide.
- **Slide Count & Geometry:** `19` slides (`12,192,000 × 6,858,000` EMU widescreen 16:9). All XML and `.rels` files validated without parse errors.
- **LibreOffice Conversion & Full Visual Inspection:** Converted via LibreOffice (`impress_pdf_Export`, exit code `0`) and rendered via `pdftoppm -png -r 120`. Visually inspected all `19` slides (`slide-01` through `slide-19`), catching and fixing two layout defects during validation:
  1. Removed duplicate `<?xml ...?>` headers that initially broke `slide1.xml.rels` and `slide19.xml`, restoring authentic Amrita textured cover and Thank You backgrounds.
  2. Set explicit top-aligned bounding geometry on Slide 1's Department and School subtitles and tightened `roundRect` corner guide (`adj = 3500`) across content cards.
- **Slide Index (`19` Slides):**
  1. Title Slide (`Reliability-Aware Adaptive Aggregation and Personalized Federated Learning for Cross-Domain Brain Tumour Segmentation`, placeholders retained for Student Researcher and Faculty Mentor)
  2. `Introduction & Problem Statement`
  3. `Research Novelty & Contributions`
  4. `Overall NEUROVERSE Architecture`
  5. `Dataset Description: BraTS 2021 & BraTS-Africa`
  6. `Data Preprocessing & Orientation Fix`
  7. `Shared 3D U-Net Architecture & Loss`
  8. `Federated Workflow & Heterogeneity Scenarios`
  9. `Baseline Algorithms: FedAvg, FedProx & SCAFFOLD`
  10. `Proposed DDPF-Neuro v1 (Phase 6 Formulation)`
  11. `Methodological Refinement: DDPF-Lite & DDPF-v2 R1`
  12. `Phase 6 Results: Five-Client Matrix, Ablation & Stress`
  13. `Phase 8 Track 1: Zero-Shot External Evaluation`
  14. `Phase 8 Track 2: Six-Client Cross-Domain FL`
  15. `Phase 8 Track 3: Heterogeneity & Personalization`
  16. `Qualitative Segmentation & Training Curves`
  17. `Statistical Analysis, Diagnostics & Clinics`
  18. `Conclusion & Scientific Boundaries`
  19. `Thank You`

---

## 4. Verification of Scientific Integrity & Unimplemented Items

- **Phase Separation:** Phase 6 (`5C` synthetic BraTS 2021, `DDPF-Neuro v1`, simulated corruption stress tests) and Phase 8 (`6C` BraTS 2021 + BraTS-Africa `C6`, Track 1 zero-shot, Track 2 3-seed cross-domain FL, Track 3 single-seed heterogeneity + Ditto client-matched evaluation, Track 4 diagnostics & Holm tests) are strictly separated throughout both the report and slide deck.
- **Honest Statistical & Methodological Boundaries:** Neither deliverable claims statistically significant global Dice superiority of DDPF-Lite or DDPF-v2 R1 over FedAvg (`H1` Holm `p = 0.4061`, `H2` Holm `p = 0.1382` on African Glioma), nor claims Phase 8 six-client corruption stress tests were executed (`NOT RUN`), nor claims formal Differential Privacy, Secure Aggregation, or clinical deployment. Unrelated `Swin UNETR` and `quantum` branches were excluded.
- **Personal Metadata:** Student Researcher (`[Student Name / Roll No. Placeholder]`), Faculty Mentor (`[Mentor Name Placeholder]`, `[Designation Placeholder]`), and DOCX Author placeholders were left unfabricated for user completion.
