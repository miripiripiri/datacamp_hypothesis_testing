import numpy as np
import pandas as pd
import pyarrow as pa
import pingouin
from scipy.stats import t, chisquare, norm

# Question: While trying to determine why some shipments are late, you may wonder if the weight of the shipments
# that were on time is less than the weight of the shipments that were late. The late_shipments dataset has been
# split into a "yes" group, where late == "Yes" and a "no" group where late == "No". The weight of the shipment
# is given in the weight_kilograms variable.
# Standard deviation and sum of the "Yes" group and the "No" group are given.
# Null Hypothesis: The mean weight of shipments that weren't late is the same as the mean weight of the
# shipments that were late.

late_shipments = pd.read_feather("late_shipments.feather")

xbar_no = 1897.7912673056444
xbar_yes = 2715.6721311475408
s_no = 3154.0395070841687
s_yes = 2544.688210903328
n_no = 939
n_yes = 61

# Calculate the numerator of the test statistic
numerator = xbar_no - xbar_yes

# Calculate the denominator of the test statistic
denominator = np.sqrt(s_no ** 2 / n_no + s_yes ** 2 / n_yes)

# Calculate the test statistic
t_stat = numerator / denominator

# Print the test statistic
print("test statistic: " + str(t_stat))

# Calculate the degrees of freedom
degrees_of_freedom = n_no + n_yes - 2

# Calculate the p-value from the test stat
p_value = t.cdf(t_stat, df=degrees_of_freedom)

# Print the p_value
print("p value: " + str(p_value))
print("Reject null hypothesis")

# Run an ANOVA for pack_price across shipment_mode
anova_results = pingouin.anova(dv='pack_price',
                               between='shipment_mode',
                               data=late_shipments,
                               detailed=False)

# Print anova_results
print("ANOVA results: " + str(anova_results))

# Perform a pairwise t-test on pack price, grouped by shipment mode
pairwise_results = pingouin.pairwise_tests(data=late_shipments,
                                           dv="pack_price",
                                           between="shipment_mode",
                                           padjust="none")

# Print pairwise_results
print("Pairwise results: " + str(pairwise_results))

# Hypothesize that the proportion of late shipments is 6%
p_0 = 0.06

# Calculate the sample proportion of late shipments
p_hat = (late_shipments['late'] == "Yes").mean()

# Calculate the sample size
n = len(late_shipments)

# Print p_hat and n
print("p hat: " + str(p_hat))
print("n: " + str(n))

# Calculate the numerator and denominator of the test statistic
numerator = p_hat - p_0
denominator = np.sqrt(p_0 * (1 - p_0) / n)

# Calculate the test statistic
z_score = numerator / denominator

# Print the result
print("z score: " + str(z_score))

# Calculate the p-value from the z-score
p_value = 1 - norm.cdf(z_score)

# Print the p-value
print("p value: " + str(p_value))
print("Fail to reject null hypothesis.")

# Proportion of freight_cost_group grouped by vendor_inco_term
props = late_shipments.groupby('vendor_inco_term')['freight_cost_groups'].value_counts(normalize=True)

# Print proportions
print(props)

# Count total for each incoterm vendor
incoterm_counts = late_shipments['vendor_inco_term'].value_counts()
incoterm_counts_df = incoterm_counts.to_frame()
incoterm_counts_df.rename(columns={ incoterm_counts_df.columns[0]: "n" }, inplace = True)

print(incoterm_counts_df)

# 0.732, 0.111, 0.1, 0.056, 0.001
# Generate dataframe for hypothesized incoterm counts using the hypothesized proportions
# EXW = 0.735, FCA = 0.109, DDP = 0.98, CIP = 0.057 and DDU = 0.001 and the incoterm counts calculated above.
hypothesized_incoterm_counts = [['EXW', (735)], ['FCA', (109)], ['DDP', (98)], ['CIP', (57)], ['DDU', 1]]
hyp_inco_counts_df = pd.DataFrame(data=hypothesized_incoterm_counts, columns=['vendor', 'hyp_counts'])

print(hyp_inco_counts_df)

# Perform a goodness of fit test on the incoterm counts n
gof_test = chisquare(f_obs=incoterm_counts_df['n'],
                     f_exp=hyp_inco_counts_df['hyp_counts'])

# Print gof_test results
print(gof_test)

# Generate two dataframes.
# dem_votes contains US democrat votes in 2012 and 2016
# repub_votes contains US republican votes in 2008 and 2012
dem_votes = pd.read_feather("dem_votes_potus_12_16.feather")
repub_votes = pd.read_feather("repub_votes_potus_08_12.feather")

# Calculate the differences from 2012 to 2016
dem_votes['diff'] = dem_votes['dem_percent_12'] - dem_votes['dem_percent_16']

# Conduct a t-test on diff
test_results = pingouin.ttest(x=dem_votes['diff'],
                              y=0,
                              alternative="two-sided")

# Print the test results
print(test_results)
