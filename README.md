# Airtel Care and Retention Desk: Build and Evaluate

Capstone project, Data Science and AI Program, E&ICT Academy, IIT Roorkee.
All data is synthetic. Money is in Indian Rupees (INR).

## How to run

Run every command from the repository root, in this order.

```
python -m pip install -r requirements.txt
python generate_data.py
python part_a_clean.py
python schema_check.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python -m pytest -q tests/test_charts.py | Out-File -Encoding utf8 outputs/pytest_charts.txt
```

(`part_a_clean.py` calls `part_a_ingest.py` itself, so the ticket fetch and `outputs/ingest_report.json` are produced by it.)

## Part A answers

**A-1.** The three audit findings that would distort a churn model most are the duplicates, the inconsistent labels, and the missing or impossible numbers. First, there are 30 exact duplicate rows and 20 stale key duplicates (audit_report.csv), so 50 subscribers would be counted twice, the stale copies carry old charges, and one subscriber could land in both the training and the test set. Second, contract has 13 distinct raw spellings and city has 32, for only 3 contracts and 8 cities, so the model would treat one contract as several different groups and split its signal. Third, tenure_months is missing in 90 rows and monthly_charges_inr in 60, with 6 impossible tenures and 8 charges that are not positive, and these are among the strongest churn drivers, so leaving them in would either drop rows or feed impossible values such as -4 or 999 months to the model.

**A-2.** I used the median within plan_id for monthly_charges_inr. The mean absolute error on 200 hidden charges was INR 194.38 for the global mean, INR 187.15 for the global median and INR 50.25 for the plan median (imputation_experiment.csv), so a wrong choice would have cost about INR 144 per imputed subscriber against the mean and about INR 137 against the global median. The plan price largely decides the bill, and plans range from INR 299 to INR 1,199, so one number for everybody is far off. The global median would be the better choice when plan_id is unknown or unreliable, or when a plan has so few subscribers that its own median is unstable.

## Part B answers

**B-1.** For a nightly job on 100 million rows I would use DuckDB. On my small tables (2,388 subscribers and 14,328 usage rows) the measured seconds in engine_comparison.csv were: q07 SQLite 0.0058, pandas 0.0064, DuckDB 0.0343; q08 SQLite 0.0223, pandas 0.3860, DuckDB 0.0376. SQLite was fastest here and DuckDB the slowest on q07, but at this size start-up costs dominate, so these numbers cannot predict 100 million rows. The choice rests on design: pandas holds the whole table in memory and its q08 (the per-subscriber rolling average) was already about 17 times slower than SQLite, while SQLite stores data row by row and is built for small transactions, not large analysis. DuckDB is built for analytical queries on large tables, processes data in chunks and uses all CPU cores. The cost of choosing DuckDB is a slower start on small data and one more library to maintain. For q05, UNION ALL gives 1,501 and UNION gives 1,261. The difference of 240 is n_intersect, the subscribers who raised both a billing and a router ticket, because UNION ALL counts them twice and UNION once (1,501 = 1,261 + 240). Use UNION ALL when every record must be counted or when no repeats are possible, because it skips the duplicate removal and is faster. Use UNION when the question is about distinct subscribers.

**B-2.**
- fk_unknown_plan: a subscriber assigned to plan P99, which does not exist. Without the foreign key, that subscriber would have no price or line, and joins to plans would silently drop them from plan reports and the feature table.
- pk_duplicate: a second row for S0001. Without the primary key, S0001 would be counted twice, inflating totals and churn rates, and one person could land in both the training and test sets later.
- unique_phone: two subscribers sharing one phone number. Without UNIQUE, the same person could be loaded twice under two ids, or retention calls could reach the wrong customer.
- not_null_name: a subscriber with no name. Without NOT NULL, a blank would pass through and break any message or report that prints the name.
- fk_unknown_subscriber: a ticket for S9999, who does not exist. Without the foreign key, the ticket would be an orphan that is counted in ticket totals but can never be linked to a subscriber, distorting resolution statistics.

## Part C answers

**C-1.**
- **T1 (one-sample t).** H0: the mean resolution time is 24 hours. H1: it is not 24. I used a one-sample test because there is one group compared with a fixed promise. t = 7.30, df 3491, p = 3.4e-13, so I reject H0. In plain words: the average ticket takes about 26.07 hours, which is longer than the 24-hour promise, and this is not chance.
- **T2 (two-sample t).** H0: weekday and weekend tickets have the same mean time. H1: they differ. The two groups contain different tickets, so they are independent and a paired test does not fit. t = -1.34, df 3490, p = 0.18, so I fail to reject H0. In plain words: there is no evidence that weekend tickets are handled faster or slower.
- **T3 (paired t).** H0: the mean change (before minus after training) is 0. H1: it is not 0. I used a paired test because the same 30 agents are measured twice. t = 4.82, df 29, p = 4.2e-5, so I reject H0. In plain words: agents resolve tickets faster after the training, and this is not luck.
- **T4 (one-way ANOVA).** H0: the four metro cities have the same mean time. H1: at least one differs. I used ANOVA because there are more than two groups, and running many pairwise t-tests would raise the false-alarm rate. F = 12.38, df 3, p = 5.0e-8, so I reject H0. In plain words: the cities do not all perform the same, and Hyderabad (28.19 to 32.06 hours) is clearly slower than Bengaluru (22.35 to 24.74). ANOVA says that a difference exists, and the confidence intervals show where.
- **T5 (chi-square).** H0: the channel mix does not depend on the city. H1: it does. I used chi-square because both variables are categories and the data is a table of counts, not a mean. chi-square = 42.39, df 6, p = 1.5e-7, so I reject H0. In plain words: customers in different cities choose app, call and store in different proportions.

**C-2.** In error_rates.csv, when H0 is true (true mean 24) the measured Type I error rate is 0.0685 at 40 tickets per study and 0.0555 at 160, both close to the 5% promised by alpha = 0.05 (the small sample is a little higher, because the data is skewed). When H0 is false (true mean 28) the power is 0.26 at 40 tickets and 0.8915 at 160. With 40 tickets a real 4-hour slowdown is missed about three times in four; with 160 it is caught about nine times in ten. Moving from 40 to 160 costs 120 extra tickets to review per study (four times the work) and raises the power by about 0.63, while the false-alarm rate stays near 5%. For a real slowdown of this size the extra reviewing is worth it.

**C-3.**
- **chart_city_bar.** Audience: regional care managers deciding where to add staff. Message: Hyderabad is slowest, with 30.1 hours on average against 23.5 in Bengaluru (confidence_intervals.csv). A bar chart fits because it compares one number across four separate categories, and the y-axis starts at 0 so the bar heights are not misleading.
- **chart_resolution_hist.** Audience: the care head who owns the "resolved quickly" promise. Message: the median ticket takes 21.9 hours, but a long tail runs past 86 hours. A histogram fits because the question is about the shape of one numeric variable, and it shows the skew (2.06) that an average alone would hide.
- **chart_corr_heatmap.** Audience: the data science team choosing churn features. Message: retention_offer_declined has the strongest link to churn (r = 0.82), which is a warning sign of leakage (Part D checks this). A heatmap fits because it shows many pairwise correlations in one view, so strong links and redundant features stand out together.

**C-4.** From outliers.csv the IQR rule flags 254 tickets at multiplier 1.0, 160 at 1.5 and 34 at 3.0, and the z-score rule at 3 flags 64. I would send the 160 tickets flagged by IQR 1.5 (about 4.6% of the 3,492 closed tickets, above 59.9 hours) for manual review. A stricter rule (IQR 3.0, above 86.9 hours) sends only 34 tickets and misses 126 clearly slow tickets that the 1.5 rule catches. A looser rule (IQR 1.0, above 50.9 hours) sends 254 tickets, which is 94 more reviews (59% more work) for tickets that are only moderately slow. The z-score rule is weaker for this data: the long tail inflates the mean and the standard deviation, so it flags only 64 tickets and misses many slow ones.