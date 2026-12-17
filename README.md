# Urea Dose Estimator for Wheat Fields Based on Soil Tests

**Case Study No. 132 · Module IV · Supervised Learning: Regression · CO3**

A block agriculture office wants to estimate a stage-specific urea dose for a wheat field from available soil nitrogen, soil organic carbon, field area and crop stage. This academic demonstration uses NumPy to simulate seasonal demand, compares two regression models by held-out test error, and uses Streamlit to show the model estimate, capped rate and total for the field. [Original problem statement](ML.pdf)

The project uses Python 3.11, NumPy, Pandas, scikit-learn, Matplotlib, Joblib, Jupyter Notebook, Streamlit and Python unittest.

## Deliverables and project layout

```text
ML/
├── ML.pdf
├── data/wheat_fields.csv
├── notebooks/model_selection.ipynb
├── models/
│   ├── urea_model.joblib
│   └── model_metadata.json
├── tests/
│   ├── test_app.py
│   └── test_table.csv
├── app.py
├── generate_data.py
├── utils.py
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset contains 500 records. The executed notebook contains the plots and model comparison. The Joblib file stores the fitted pipeline, while the JSON records its scores, seed, versions, units, limit and observed training ranges. The Streamlit app uses the pipeline to estimate doses. The generated test table compares ten independent expected results with the values rendered by the app.

## Synthetic dataset and seasonal demand

| Column | Meaning | Synthetic sampling range or unit |
| --- | --- | --- |
| `soil_nitrogen` | Available soil nitrogen | 150–600 kg/ha |
| `organic_carbon` | Soil organic carbon | 0.2–1.2% |
| `field_area` | Field size | 0.5–5.0 hectares |
| `crop_stage` | Wheat growth stage | Five categories below |
| `urea_applied` | Simulated urea application rate | kg urea/ha |

The generator uses a local NumPy random generator with seed **42**, uniform sampling for numeric inputs and 100 records per stage. It calculates targets from the rounded inputs, then shuffles the rows reproducibly. These ranges and baselines are modelling choices for the demonstration.

| Stage | Illustrative baseline urea demand (kg/ha) |
| --- | ---: |
| Sowing | 105 |
| Crown Root Initiation | 145 |
| Tillering | 115 |
| Jointing | 65 |
| Grain Filling | 15 |

```text
nitrogen_deficiency = (600 - soil_nitrogen) / 450
carbon_deficiency = (1.2 - organic_carbon) / 1.0
demand_factor = 0.35 + 0.35 × nitrogen_deficiency
                    + 0.15 × carbon_deficiency
                    + 0.20 × nitrogen_deficiency²
urea_applied = max(0, stage_baseline × demand_factor + noise)
```

Lower nitrogen and lower organic carbon increase the simulated requirement. The quadratic term represents a simplified nonlinear nitrogen effect. Stage changes the baseline, and Gaussian noise with standard deviation 3 kg/ha represents minor unexplained variation. The generator rounds the rate to two decimal places and leaves values above the demonstration cap available for training.

Both models use field area as a feature. The target formula omits area because a larger field needs more total urea at a given rate. Finite sampling and noise can still produce small changes in the predicted rate as area changes.

## Training and model selection

Both models use the same fixed-seed 80:20 split of **400 training** and **100 test** records. Each pipeline standardizes numeric columns and one-hot encodes crop stage using parameters learned from training rows. One-hot encoding gives each stage an indicator column and avoids imposing numerical spacing between stages.

Linear Regression fits weighted contributions from the features. Degree 2 Polynomial Regression adds squared terms and pairwise interactions, then fits Linear Regression. Test RMSE measures prediction errors in kg urea/ha and gives larger misses more weight.

| Model | Test RMSE (kg/ha) |
| --- | ---: |
| Linear Regression | 8.5274 |
| Degree 2 Polynomial Regression | 3.6324 |

Degree 2 Polynomial Regression had the lower test RMSE. The notebook saves the evaluated training-only fit. For differences at or below 0.000001 kg/ha, selection favors Linear Regression for simplicity.

## Dose calculation and warnings

The app shows the raw model estimate, the suggested rate and the total field dose. It limits the suggestion to **0–130 kg urea/ha per stage**, then multiplies by hectares to obtain total kilograms. It also displays the maximum field quantity under the cap. The model already predicts urea, so this calculation requires no nitrogen-to-urea conversion.

Conventional urea contains approximately 46% nitrogen. For this demonstration, an illustrative 60 kg N/ha allocation corresponds to 60 ÷ 0.46 ≈ 130.43 kg urea/ha, rounded to 130 kg/ha. This cap is a project assumption without universal agronomic validation.

A raw prediction above 130 kg/ha triggers a warning and displays the capped suggestion. A negative prediction triggers a warning and yields a zero suggestion. The app separately checks its observed training ranges of 152.4–599.6 kg/ha nitrogen, 0.20–1.20% organic carbon and 0.50–5.00 ha area. It accepts wider demonstration inputs so users can see the extrapolation warning. Boundary values are included in the training range.

## Install and run

From the project root on macOS or Linux, with Python 3.11 installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

Launch the local app using the supplied fitted pipeline:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. To regenerate the dataset and execute the notebook in place, run:

```bash
python generate_data.py
jupyter nbconvert --to notebook --execute --inplace notebooks/model_selection.ipynb
```

For interactive execution, run `jupyter notebook`, open `notebooks/model_selection.ipynb`, and run all cells.

## Test the app

```bash
python -m unittest discover -s tests -v
```

This command writes `tests/test_table.csv` from actual Streamlit AppTest submissions. The expected raw rate comes directly from the fitted pipeline. The test independently calculates the capped rate and field total, then compares the rounded results and warnings with the displayed output. This checks app integration and dose arithmetic. The held-out RMSE measures model performance on synthetic cases.

| Cases | Coverage |
| --- | --- |
| TC01–TC05 | One normal input for each crop stage |
| TC06 | Low nitrogen and carbon at Crown Root Initiation. The app caps 165.98 to 130.00 kg/ha and shows range warnings. |
| TC07 | Nitrogen below the observed training minimum |
| TC08 | Carbon above the observed training maximum |
| TC09 | Carbon at its minimum and nitrogen near its training minimum |
| TC10 | TC02 soil and stage values with a larger field area |

Additional unit checks cover data reproducibility, selection, missing artifacts, negative predictions, equality at the cap, area extrapolation and invalid field areas. All four test methods and all ten app cases passed in the recorded macOS run.

## Limitations and agricultural background

The model learns an invented formula and has no agricultural field-trial validation. Its score measures performance on a synthetic holdout set. It estimates a single application stage and omits cumulative fertilizer history, irrigation, weather, wheat variety and other field conditions. Predictions outside the training ranges are less reliable. **Verify any real application with your local soil testing laboratory or agricultural expert.**

The references provide background on soil measurements, stage-wise nitrogen management and urea composition. The simulation formula, ranges, stage coefficients and demonstration cap are project assumptions.

- NABL lists available nitrogen in kg/ha and organic carbon in percent. [Soil Testing Laboratory Program](https://nabl-india.org/soil-testing-laboratory-program/)
- An ICAR study compares nitrogen application splits at different stages of durum wheat in central India. [Nitrogen scheduling for improving productivity and quality of durum wheat](https://epubs.icar.org.in/index.php/IJAgS/article/view/9827)
- A multi-location trial examines nitrogen treatments and application timings across Indian wheat-growing zones. [Nano urea’s environmental edge and economic efficacy in boosting wheat grain yield across diverse Indian agro-climates](https://pmc.ncbi.nlm.nih.gov/articles/PMC11775205/)
- A wheat nitrogen management study supplies background on conventional urea and application timing. [Efficient nitrogen management in wheat through a combination of conventional and nano urea with optimized methods and timing](https://doi.org/10.1080/01904167.2024.2316006)
