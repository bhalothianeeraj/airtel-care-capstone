airtel-care-capstone 
## Part A — Ingest, Validate and Clean

### A-1
Three audit findings in `outputs/audit_report.csv` would severely distort a churn model if left untreated:
1. **Duplicate subscriber records (`exact_duplicate_rows = 30`, `key_duplicate_rows_after_exact = 20`)**: Repeated subscribers inflate sample weights and risk leaking the same customer into both training and test splits, artificially inflating validation metrics while introducing stale `monthly_charges_inr` values from older snapshots.
2. **Unnormalized categorical strings (`contract_distinct_raw = 13`, `city_distinct_raw = 32`)**: Typographical, spacing, and casing variants split the 3 true contract types and 8 true cities into fragmented dummy features, diluting signal and weakening model coefficients.
3. **Impossible numeric values (`tenure_out_of_range = 6`, `monthly_charges_not_positive = 8`) alongside missingness (`missing_tenure_months = 90`, `missing_monthly_charges_inr = 60`)**: Extreme outliers like `tenure_months = 999` or negative monthly charges skew feature means, standard scaling, and linear decision boundaries.

### A-2. Trade-off
In `outputs/imputation_experiment.csv`, imputing `monthly_charges_inr` with **plan_median** achieved an MAE of **INR 50.25**, compared with **INR 187.15** for **global_median** and **INR 194.38** for **global_mean**. I chose **plan_median** because pricing is tightly anchored to `plan_id`; choosing global_median or global_mean instead would have added roughly **INR 136.90 to INR 144.13** in average error per imputed subscriber. However, a global median (or global mean) would be better when a subgroup has very few non-missing rows (such as a newly launched or niche plan) where a within-group median becomes noisy or undefined.
# Airtel Care and Retention Desk Capstone

## How to run

Run every command from the repository root with the virtual environment active:

```bash
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
cp outputs/sql_q09_features.csv outputs/subscriber_features.csv
python part_b_reconcile.py
```

## Part B — Relational Layer and SQL Answers

### B-1. Trade-off
In `outputs/engine_comparison.csv` on this small dataset (2,388 subscribers in `q07` and 14,328 usage rows in `q08`), **SQLite** was fastest on `q07` (**0.0104 s** vs **0.0150 s** for pandas and **0.1824 s** for DuckDB, which pays a one-time startup cost on the first query), while **DuckDB** was already fastest on `q08` (**0.0182 s** vs **0.0404 s** for SQLite and **0.0705 s** for pandas). For a nightly batch job on **100 million rows**, I would choose **DuckDB** for both `q07` and `q08` because its vectorized, multi-threaded columnar engine handles large window partitions and spills to disk cleanly, whereas pandas would exhaust memory and SQLite is single-threaded and row-oriented. Choosing DuckDB costs higher cold-start overhead on tiny tables, an extra non-standard-library dependency, and weaker support for high-concurrency row-level updates compared to a transactional database.

From `outputs/sql_q05_set_operations.csv`, **`UNION ALL`** returns **1,501** rows while **`UNION`** returns **1,261** rows—a difference of **240** subscribers who raised both a billing ticket and a router ticket (`n_intersect = 240`). Use **`UNION`** when you need each distinct entity counted once (such as a unique outreach list), and use **`UNION ALL`** when repeated appearances carry meaning (such as total category-level ticket engagements) or when the inputs are already disjoint and you want to avoid the extra deduplication cost.

### B-2. Constraint Protection
* **`fk_unknown_plan` (`P99`):** Prevents assigning a subscriber to a non-existent or mistyped plan ID; without it, downstream `INNER JOIN plans` queries (`q02_plan_summary`, `q09_features`) would silently drop the subscriber from revenue summaries and churn modeling.
* **`pk_duplicate` (`S0001`):** Prevents inserting a second row for the same `subscriber_id`; without it, downstream joins with `tickets` and `monthly_usage` would fan out, double-counting revenue, ticket counts, and model training rows.
* **`unique_phone`:** Prevents two subscriber accounts from sharing the same phone number; without it, phone-based support lookups, OTPs, and retention alerts could match the wrong subscriber or expose another account's details.
* **`not_null_name`:** Prevents storing a subscriber without a name; without it, name-based lookups (`q01_filter`), support agent greetings, and personalized retention outreach would fail or silently omit the customer.
* **`fk_unknown_subscriber` (`S9999`):** Prevents logging a ticket for a subscriber who does not exist; without it, orphan tickets would inflate care workload counts while failing to link back to subscriber features in `q09_features`.