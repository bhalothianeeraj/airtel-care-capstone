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
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
## Part C — Statistical Evidence

### C-1. Hypothesis Tests (`outputs/hypothesis_tests.csv`)
* **T1 (One-sample t-test on closed-ticket resolution hours, `n = 3,492`):**
  * `H0`: Mean resolution time equals `24` hours (`mu = 24`).
  * `H1`: Mean resolution time differs from `24` hours (`mu != 24`).
  * *Why this test:* Compares a single sample mean (`26.07` hours) against a fixed benchmark (`24` hours) rather than comparing two groups or counts.
  * *Decision (`t = 7.30`, `df = 3491`, `p < 1e-3`, `reject_H0`):* Average ticket resolution is significantly slower than the 24-hour target.
* **T2 (Two-sample t-test: weekday vs. weekend closed tickets):**
  * `H0`: Mean resolution time is equal on weekdays and weekends (`mu_weekday = mu_weekend`).
  * `H1`: Mean resolution time differs between weekdays and weekends (`mu_weekday != mu_weekend`).
  * *Why this test:* Compares the means of two independent groups of tickets (weekdays vs. weekends) rather than paired measurements on the same entities or more than two groups.
  * *Decision (`t = -1.34`, `df = 3490`, `p` between `0.10` and `0.30`, `fail_to_reject_H0`):* There is no statistically significant difference in average resolution speed between weekday and weekend tickets.
* **T3 (Paired t-test: agent `hours_before` vs. `hours_after` training, `n = 30`):**
  * `H0`: Mean change in resolution hours after training is zero (`mu_diff = 0`).
  * `H1`: Mean change in resolution hours after training is non-zero (`mu_diff != 0`).
  * *Why this test:* Each of the 30 agents was measured twice (before and after training), so pairing by agent removes between-agent baseline differences that an independent two-sample test would leave in the error term.
  * *Decision (`t = 4.82`, `df = 29`, `p < 1e-3`, `reject_H0`):* Agent resolution times improved significantly after the care-playbook training.
* **T4 (One-way ANOVA: resolution hours across Bengaluru, Delhi, Hyderabad, and Mumbai):**
  * `H0`: Mean resolution time is equal across all four metro cities (`mu_blr = mu_del = mu_hyd = mu_mum`).
  * `H1`: At least one of the four metro cities has a different mean resolution time.
  * *Why this test:* Tests mean differences across four groups at once while controlling family-wise error better than running separate pairwise t-tests across more than two groups.
  * *Decision (`F = 12.38`, between-groups `df = 3`, `p < 1e-6`, `reject_H0`):* Average resolution time differs significantly across the four metro cities, led by higher average hours in Hyderabad.
* **T5 (Chi-square test of independence: four metro cities vs. ticket channel):**
  * `H0`: Ticket channel (`app`, `call`, `store`) is independent of city across the four metro cities.
  * `H1`: Ticket channel distribution depends on city.
  * *Why this test:* Evaluates association between two categorical variables in a contingency count table rather than comparing numeric means.
  * *Decision (`chi2 = 42.39`, `df = 6`, `p < 1e-5`, `reject_H0`):* Customers in different metro cities use support channels in significantly different proportions.

### C-2. Trade-off (`outputs/error_rates.csv`)
At sample size `n = 40` (with `true_mean = 24`), the measured Type I error rate (false rejection rate under `H0: mu = 24`) is **`0.0685`** (`6.85%`), and at `n = 160` it is **`0.0555`** (`5.55%`), both close to the nominal `0.05` alpha level. At a true mean of **`28` hours**, statistical power (`1 - Type II error rate`, equal to the rejection rate when `true_mean = 28`) rises from **`0.2600`** (`26.0%`) at `n = 40` to **`0.8915`** (`89.15%`) at `n = 160`. Moving from `40` to `160` tickets per study costs **`120` extra tickets to review per study** (or **`480` extra tickets** across all four simulated scenarios, and **`240,000` extra ticket draws** across `2,000` simulated studies per scenario).

### C-3. Charts (`charts.py`)
* **Metro City Bar Chart (`chart_city_bar`):** Intended for regional care-operations leads; shows that **Hyderabad averages higher resolution hours than Bengaluru across the 4 metro cities**; a bar chart with a `0` baseline fits comparing discrete city averages without exaggerating differences visually.
* **Resolution Hours Histogram (`chart_resolution_hist`):** Intended for care quality and SLA analysts; shows that **closed-ticket resolution hours are right-skewed (`mean = 26.07` vs. `median = 21.9`) with a long upper tail**; a histogram with multiple bins fits showing distribution shape, skew, and tail concentration across `3,492` tickets.
* **Feature Correlation Heatmap (`chart_corr_heatmap`):** Intended for data scientists building the churn model; shows **pairwise linear correlations across numeric subscriber features and identifies the strongest correlation with `churned`**; a color-coded correlation matrix fits scanning many numeric feature pairs at a glance before modeling.

### C-4. Trade-off (`outputs/outliers.csv`)
On the `3,492` closed tickets (`Q1 = 14.9`, `Q3 = 32.9`, `IQR = 18.0`), the upper outlier counts are **`254` for IQR `1.0x`**, **`160` for IQR `1.5x`**, **`34` for IQR `3.0x`**, and **`64` for `|z| > 3`**. I would use the standard **`IQR 1.5x` rule (`160` tickets)** to route unusually slow tickets for manual review because it captures genuine tail delays without flooding reviewers with minor variation. A stricter rule like **`IQR 3.0x` (`34` tickets)** or **`|z| > 3` (`64` tickets)** lowers manual review workload but **misses `126` or `96` moderately slow tickets** (`160 - 34` or `160 - 64`) that may still indicate stuck cases; a looser rule like **`IQR 1.0x` (`254` tickets)** catches more slow tickets but **adds `94` extra tickets** (`254 - 160`) to manual review, increasing review effort and potentially flagging normal operational variation.