# Can an optimizer limit move the result?

[Original fit](LAVENDER-FIT.md) · [Calibration fits](results/lavender_dev_fit.csv)

Twelve of the initial 900 development jobs (including analytic and tree fits) returned an optimizer warning at 300 iterations. The maximum absolute gradient component recorded over these jobs is 0.000255 or less. Neither of the two primary cross-fitted choices hit that limit. Keep the original estimates and votes. This is a separate sensitivity test specified before grading the new combinations on test.

Recreate every warned column with the same starting point, counts and folds. Verify the recorded hash and decisions. Continue optimization from that point using up to 2,000 more iterations. Quantify changes in objective, stationarity and decisions. Repeat for any full-data fit receiving the same warning. Report the resulting selection on recalculated calibration votes. Assess the maximum possible change to scores from the number of differing votes at a width, even for competing fits that were not selected. Do not silently drop a competitor or pick whichever iteration later performs better on test.
