
**Article**

What Makes Sustainability Matter? Consumer Preferences and Purchase Intentions for Salmon
Code author and responsible researcher: Dr Mausam Budhathoki


## 1. Files

- DCE_TPB_integrated_final.xlsx — analytical dataset.
- Python_code_DCE_TPB_integrated.py — Python analysis script.
- requirements.txt — required Python packages.
- README.txt — data description and execution instructions.

## 2. Running the analysis

Place all files in the same folder and open a terminal in that folder.

Install the required packages:

python -m pip install -r requirements.txt

Run the analysis:

python Python_code_DCE_TPB_integrated.py

The script automatically reads the Excel dataset (Sheet 1) and saves results in a new timestamped folder. An alternative dataset path can be specified using --data. Additional options are available using --help.

The optional --smoke-test argument runs a synthetic example rather than the empirical analysis.

## 3. Dataset

The dataset contains 352 respondents, 4,224 choice situations and 16,896 alternative-level observations. Each respondent completed 12 choice tasks involving three salmon products and an opt-out alternative.

The experimental design comprises 24 distinct choice sets, 72 product-profile positions and 70 unique attribute combinations.

**Variables**

- id, choice_id: respondent and choice-task identifiers.
- chosen: selected alternative indicator.
- organic, wild: production-method indicators.
- eco_label, nudge: environmental label indicators, with nudge representing the graphical CO₂ label.
- low_carbon, medium_carbon: carbon-footprint information indicators.
- price, price10: price in DKK/kg and price divided by 10, respectively.
- position2, position3: displayed alternative-position indicators.
- optout: opt-out indicator.
- ATT_z, SN_z, PBC_z, TRUST_z: standardised psychological factor scores.
- INT_z: standardised purchase-intention measure.

Reference categories are conventional farming, no environmental label, high-carbon information and the first product position. Psychological and environmental attribute interactions are generated within the script.

## 4. Model estimation

The script estimates two panel mixed logit models:

- M2: psychologically integrated model (17 parameters).
- M3: extended model with eight environmental attribute interactions (25 parameters).

Both models use five independent normally distributed random coefficients, 2,048 scrambled Sobol draws (seed = 2027), simulated maximum likelihood and respondent-level robust standard errors. Holm adjustment is applied to the eight environmental attribute interaction tests.

Price is centred during estimation, with the opt-out constant and its uncertainty transformed back to the original price parameterisation for reporting.

## 5. Outputs and analytical coverage

The script generates experimental-design diagnostics, model estimates, robust standard errors, model-fit statistics, joint interaction tests and simulation-stability comparisons. These outputs support Supplementary Tables S1, S2, S13, S15 and S17.

The simulation-stability comparison uses archived 256-draw estimates. Psychological scores are provided as precomputed inputs.

The original R analyses, CFA/SEM, cross-validation, conditional logit sensitivity analysis and reference-design efficiency calculation are not reproduced by this script.