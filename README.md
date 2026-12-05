airtel-care-capstone 
## Part A — Ingest, Validate and Clean

### A-1
Three audit findings in `outputs/audit_report.csv` would severely distort a churn model if left untreated:
1. **Duplicate subscriber records (`exact_duplicate_rows = 30`, `key_duplicate_rows_after_exact = 20`)**: Repeated subscribers inflate sample weights and risk leaking the same customer into both training and test splits, artificially inflating validation metrics while introducing stale `monthly_charges_inr` values from older snapshots.
2. **Unnormalized categorical strings (`contract_distinct_raw = 13`, `city_distinct_raw = 32`)**: Typographical, spacing, and casing variants split the 3 true contract types and 8 true cities into fragmented dummy features, diluting signal and weakening model coefficients.
3. **Impossible numeric values (`tenure_out_of_range = 6`, `monthly_charges_not_positive = 8`) alongside missingness (`missing_tenure_months = 90`, `missing_monthly_charges_inr = 60`)**: Extreme outliers like `tenure_months = 999` or negative monthly charges skew feature means, standard scaling, and linear decision boundaries.

### A-2. Trade-off
In `outputs/imputation_experiment.csv`, imputing `monthly_charges_inr` with **plan_median** achieved an MAE of **INR 50.25**, compared with **INR 187.15** for **global_median** and **INR 194.38** for **global_mean**. I chose **plan_median** because pricing is tightly anchored to `plan_id`; choosing global_median or global_mean instead would have added roughly **INR 136.90 to INR 144.13** in average error per imputed subscriber. However, a global median (or global mean) would be better when a subgroup has very few non-missing rows (such as a newly launched or niche plan) where a within-group median becomes noisy or undefined.

## Part A — Ingest, Validate and Clean

### A-1
Three audit findings in `outputs/audit_report.csv` would distort a churn model if left untreated:
1. **Duplicate subscriber records (`exact_duplicate_rows = 30`, `key_duplicate_rows_after_exact = 20`)**: Repeated subscribers inflate sample weights and risk leaking the same customer across train and test splits while carrying stale `monthly_charges_inr` values.
2. **Unnormalized categorical strings (`contract_distinct_raw = 13`, `city_distinct_raw = 32`)**: Extra spaces, casing differences, and typos fragment the 3 true contract types and 8 true cities into noisy dummy columns.
3. **Impossible numeric values (`tenure_out_of_range = 6`, `monthly_charges_not_positive = 8`) and missing values (`missing_tenure_months = 90`, `missing_monthly_charges_inr = 60`)**: Extreme values such as negative charges or 999-month tenure skew feature scaling and linear model coefficients.

### A-2. Trade-off
In `outputs/imputation_experiment.csv`, imputing `monthly_charges_inr` with **plan_median** achieved an MAE of **INR 50.25**, compared with **INR 187.15** for **global_median** and **INR 194.38** for **global_mean**. I chose **plan_median** because charges closely follow `plan_id`; using global_median or global_mean instead would have cost roughly **INR 136.90 to INR 144.13** more average error per imputed subscriber. A global median would be better when a plan has very few non-missing rows (such as a brand-new or niche plan), where a within-plan median becomes noisy or undefined.

