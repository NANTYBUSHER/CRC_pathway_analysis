#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Primary analysis for colorectal cancer pathway mutation burden
"""

import pandas as pd
from scipy.stats import chi2_contingency, kruskal, spearmanr, fisher_exact
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings('ignore')

# ====================
# 1. Read data and understand the structure
# ====================
print("Reading data...")
df = pd.read_excel('./data/colorectal_cancer_table.xlsx', sheet_name='Sheet1')
print(f"Raw data shape: {df.shape}")

# Feature names are in the first column
feature_names = df.iloc[:, 0].tolist()

# Patient data are in columns 2 to 120 (119 patients)
patient_data = df.iloc[:, 1:120]  # columns 2 to 120
print(f"Number of patients: {patient_data.shape[1]}")

# ====================
# 2. Transpose data: patients as rows, features as columns
# ====================
print("\nTransposing data...")
patient_data_transposed = patient_data.T
patient_data_transposed.columns = feature_names
patient_data_transposed.index = [f"Patient{i}" for i in range(1, 120)]
patient_data_transposed = patient_data_transposed.reset_index().rename(columns={'index': 'Patient_ID'})

print(f"Transposed data shape: {patient_data_transposed.shape}")

# ====================
# 3. Define key clinical variables to analyze
# ====================
key_clinical_vars = [
    '性别',
    '年龄',
    '左右半结肠',
    '肿瘤位置',
    '基因检测类型',
    '肿瘤类型',
    '病理类型',
    '肿瘤分化',
    '脉管癌栓1有',
    '神经侵犯1有',
    '肿瘤出芽',
    'T',
    'N',
    'M',
    'TNM分组',
    'TNM分期',
    'HER-2',
    'HER-2扩增',
    'MMR综合',
    '癌结节1有',
    'EMVI',
    '肿瘤切缘',
    'TLN',
    'PLN',
    '癌结节（枚）',
    'TRG-CAP',
    'MRD（0阴性，1阳性）',
    'MSI组化',
    'MSIpCR',
    '胚系变异',
    '多态性-BCL2L11',
    'HLA-A 分型及杂合性',
    'HLA-B 分型及杂合性',
    'HLA-C 分型及杂合性'
]

# Check which variables exist in the data
existing_vars = []
for var in key_clinical_vars:
    if var in patient_data_transposed.columns:
        existing_vars.append(var)

print(f"\nClinical variables to be analyzed ({len(existing_vars)}):")
for i, var in enumerate(existing_vars, 1):
    print(f"  {i:2d}. {var}")

# ====================
# 4. Identify gene columns
# ====================
print("\nIdentifying gene columns...")
all_columns = patient_data_transposed.columns.tolist()
gene_cols = []
for col in all_columns:
    if col not in existing_vars and col != 'Patient_ID':
        gene_cols.append(col)

print(f"Identified {len(gene_cols)} gene columns")

# ====================
# 5. Process gene mutation data
# ====================
print("\nProcessing gene mutation data...")
gene_data = patient_data_transposed[['Patient_ID'] + gene_cols].copy()

for gene in gene_cols:
    def convert_gene_value(x):
        if pd.isna(x):
            return 0
        x_str = str(x).strip()
        if x_str in ['I', 'II', 'III', 'IV', 'V', '1', '2', '3', '4', '5', 'P', 'p']:
            return 1
        elif x_str in ['0', '野生型', '野生', 'WT', 'wt', '阴性', '无', '']:
            return 0
        else:
            try:
                return 1 if float(x_str) > 0 else 0
            except:
                return 0

    gene_data[gene] = gene_data[gene].apply(convert_gene_value)

# Calculate mutation frequencies
print("\nHigh-frequency genes (mutation rate >10%):")
mutation_rates = {}
for gene in gene_cols:
    mutation_rate = gene_data[gene].mean()
    mutation_rates[gene] = mutation_rate
    if mutation_rate > 0.1:
        print(f"  {gene}: {mutation_rate:.1%}")

# ====================
# 6. Special analysis: gene panel type (40 vs 1021)
# ====================
print("\n" + "=" * 70)
print("Special analysis: gene panel type (40 vs 1021)")
print("=" * 70)

if '基因检测类型' in existing_vars:
    # Distribution of panel types
    test_dist = patient_data_transposed['基因检测类型'].value_counts()
    print(f"Panel type distribution:\n{test_dist}")

    # Merge data
    merged_data = pd.merge(
        gene_data,
        patient_data_transposed[['Patient_ID', '基因检测类型']],
        on='Patient_ID',
        how='inner'
    )

    # Separate groups
    group_40 = merged_data[merged_data['基因检测类型'] == 40]
    group_1021 = merged_data[merged_data['基因检测类型'] == 1021]

    print(f"\n40‑gene panel group: {len(group_40)} patients")
    print(f"1021‑gene panel group: {len(group_1021)} patients")

    if len(group_40) > 5 and len(group_1021) > 5:
        results = []

        for gene in gene_cols:
            rate_40 = group_40[gene].mean()
            rate_1021 = group_1021[gene].mean()
            rate_diff = rate_1021 - rate_40

            if (group_40[gene].sum() > 0 or group_40[gene].count() - group_40[gene].sum() > 0) and \
                    (group_1021[gene].sum() > 0 or group_1021[gene].count() - group_1021[gene].sum() > 0):
                try:
                    contingency = pd.crosstab(merged_data['基因检测类型'], merged_data[gene])
                    if contingency.shape == (2, 2):
                        odds_ratio, p_value = fisher_exact(contingency)

                        results.append({
                            'gene': gene,
                            'mutation_rate_40': rate_40,
                            'mutation_rate_1021': rate_1021,
                            'rate_diff': rate_diff,
                            'p_value': p_value,
                            'odds_ratio': odds_ratio,
                            'mutation_rate_overall': merged_data[gene].mean()
                        })
                except:
                    continue

        if results:
            results_df = pd.DataFrame(results)

            # Multiple testing correction
            _, fdr_p, _, _ = multipletests(results_df['p_value'], method='fdr_bh')
            results_df['fdr'] = fdr_p

            significant = results_df[results_df['p_value'] < 0.05].sort_values('rate_diff', ascending=False)

            print(f"\nFound {len(significant)} genes with significant difference between groups (p<0.05)")

            if len(significant) > 0:
                print("\nGenes with significantly higher mutation rate in the 1021‑gene panel:")
                high_in_1021 = significant[significant['rate_diff'] > 0]
                for idx, row in high_in_1021.head(10).iterrows():
                    print(f"  {row['gene']}: 40‑panel={row['mutation_rate_40']:.1%}, "
                          f"1021‑panel={row['mutation_rate_1021']:.1%}, "
                          f"diff=+{row['rate_diff'] * 100:.1f}%, p={row['p_value']:.4f}")

                print("\nGenes with significantly higher mutation rate in the 40‑gene panel:")
                high_in_40 = significant[significant['rate_diff'] < 0]
                for idx, row in high_in_40.head(10).iterrows():
                    print(f"  {row['gene']}: 40‑panel={row['mutation_rate_40']:.1%}, "
                          f"1021‑panel={row['mutation_rate_1021']:.1%}, "
                          f"diff={row['rate_diff'] * 100:.1f}%, p={row['p_value']:.4f}")

            # Save results
            results_df.to_excel('gene_panel_comparison_analysis.xlsx', index=False)
            print(f"\n✅ Results saved: gene_panel_comparison_analysis.xlsx")
    else:
        print("One group has too few patients; statistical test skipped.")
else:
    print("Column '基因检测类型' not found.")


# ====================
# 7. Improved analysis function: sort by FDR, relax gene filtering
# ====================
def analyze_clinical_variable_improved(gene_data, clinical_data, clinical_var, mutation_rates, gene_cols):
    """
    Improved analysis: sort by FDR, relax gene filtering.
    """
    print(f"\n{'=' * 50}")
    print(f"Analyzing: {clinical_var}")
    print(f"{'=' * 50}")

    if clinical_var not in clinical_data.columns:
        print("Variable not found.")
        return None

    unique_vals = clinical_data[clinical_var].dropna().unique()
    n_unique = len(unique_vals)

    print(f"Number of categories: {n_unique}")
    print(f"Example categories: {list(unique_vals)[:10]}")

    # Merge data
    merged_data = pd.merge(
        gene_data,
        clinical_data[['Patient_ID', clinical_var]],
        on='Patient_ID',
        how='inner'
    ).dropna(subset=[clinical_var])

    if len(merged_data) < 20:
        print(f"Insufficient sample size ({len(merged_data)} patients)")
        return None

    print(f"Valid samples: {len(merged_data)} patients")

    # Determine variable type
    var_type = 'unknown'
    if n_unique == 2:
        var_type = 'binary'
        print(f"Type: binary")
    elif n_unique <= 5:
        var_type = 'categorical_small'
        print(f"Type: multi‑category (small, {n_unique} classes)")
    else:
        try:
            pd.to_numeric(clinical_data[clinical_var])
            var_type = 'continuous'
            print(f"Type: continuous")
        except:
            var_type = 'categorical_large'
            print(f"Type: multi‑category (large, {n_unique} classes)")

    # Relax gene filtering: include genes with mutation rate > 2%
    high_freq_genes = []
    for gene in gene_cols:
        if mutation_rates.get(gene, 0) > 0.02:
            high_freq_genes.append(gene)

    print(f"Analyzing {len(high_freq_genes)} genes (mutation rate > 2%)")

    results = []

    for gene in high_freq_genes:
        if var_type == 'binary':
            try:
                clinical_binary = pd.factorize(merged_data[clinical_var])[0]
                contingency = pd.crosstab(merged_data[gene], clinical_binary)
                if contingency.shape == (2, 2):
                    odds_ratio, p_value = fisher_exact(contingency)

                    group0_rate = merged_data[merged_data[clinical_var] == unique_vals[0]][gene].mean()
                    group1_rate = merged_data[merged_data[clinical_var] == unique_vals[1]][gene].mean()

                    results.append({
                        'gene': gene,
                        'clinical_variable': clinical_var,
                        'var_type': 'binary',
                        'p_value': p_value,
                        'odds_ratio': odds_ratio,
                        f'rate_{unique_vals[0]}': group0_rate,
                        f'rate_{unique_vals[1]}': group1_rate,
                        'rate_diff': group1_rate - group0_rate,
                        'overall_rate': merged_data[gene].mean(),
                        'mutation_rate': mutation_rates.get(gene, 0)
                    })
            except:
                continue

        elif var_type == 'categorical_small':
            groups = []
            for val in unique_vals:
                group_data = merged_data[merged_data[clinical_var] == val][gene]
                if len(group_data) >= 2:
                    groups.append(group_data)

            if len(groups) >= 2:
                try:
                    h_stat, p_value = kruskal(*groups)

                    rate_info = {}
                    for val in unique_vals:
                        rate_info[val] = merged_data[merged_data[clinical_var] == val][gene].mean()

                    rates = list(rate_info.values())
                    max_diff = max(rates) - min(rates) if rates else 0

                    rate_str = ';'.join([f"{k}:{v:.1%}" for k, v in rate_info.items()])

                    results.append({
                        'gene': gene,
                        'clinical_variable': clinical_var,
                        'var_type': 'categorical_small',
                        'p_value': p_value,
                        'h_statistic': h_stat,
                        'max_rate_diff': max_diff,
                        'group_rates': rate_str,
                        'overall_rate': merged_data[gene].mean(),
                        'mutation_rate': mutation_rates.get(gene, 0),
                        'n_groups': len(groups)
                    })
                except:
                    continue

        elif var_type == 'categorical_large':
            top_categories = merged_data[clinical_var].value_counts().head(5).index.tolist()
            groups = []
            for val in top_categories:
                group_data = merged_data[merged_data[clinical_var] == val][gene]
                if len(group_data) >= 2:
                    groups.append(group_data)

            if len(groups) >= 2:
                try:
                    h_stat, p_value = kruskal(*groups)

                    rate_info = {}
                    for val in top_categories:
                        rate_info[val] = merged_data[merged_data[clinical_var] == val][gene].mean()

                    rate_str = ';'.join([f"{k}:{v:.1%}" for k, v in rate_info.items()])

                    results.append({
                        'gene': gene,
                        'clinical_variable': clinical_var,
                        'var_type': 'categorical_large',
                        'p_value': p_value,
                        'h_statistic': h_stat,
                        'group_rates': rate_str,
                        'overall_rate': merged_data[gene].mean(),
                        'mutation_rate': mutation_rates.get(gene, 0),
                        'n_groups': len(groups)
                    })
                except:
                    continue

        elif var_type == 'continuous':
            try:
                clinical_numeric = pd.to_numeric(merged_data[clinical_var])
                corr, p_value = spearmanr(merged_data[gene], clinical_numeric)

                results.append({
                    'gene': gene,
                    'clinical_variable': clinical_var,
                    'var_type': 'continuous',
                    'p_value': p_value,
                    'spearman_corr': corr,
                    'overall_rate': merged_data[gene].mean(),
                    'mutation_rate': mutation_rates.get(gene, 0)
                })
            except:
                continue

    if results:
        results_df = pd.DataFrame(results)

        if len(results_df) > 1:
            _, fdr_p, _, _ = multipletests(results_df['p_value'], method='fdr_bh')
            results_df['fdr'] = fdr_p
        else:
            results_df['fdr'] = results_df['p_value']

        results_df = results_df.sort_values('fdr')
        significant = results_df[results_df['fdr'] < 0.1]

        print(f"\nFound {len(significant)} significant genes (FDR < 0.1)")

        if len(significant) > 0:
            print("\nTop 10 significant genes (by FDR):")
            for idx, row in significant.head(10).iterrows():
                if row['var_type'] == 'binary':
                    direction = "↑" if row['odds_ratio'] > 1 else "↓"
                    print(f"  {row['gene']:15s}: FDR={row['fdr']:.4f}, OR={row['odds_ratio']:.2f}{direction}, "
                          f"mut_rate={row['mutation_rate']:.1%}")
                elif row['var_type'] in ['categorical_small', 'categorical_large']:
                    print(f"  {row['gene']:15s}: FDR={row['fdr']:.4f}, H={row['h_statistic']:.2f}, "
                          f"mut_rate={row['mutation_rate']:.1%}")
                elif row['var_type'] == 'continuous':
                    direction = "positive ↑" if row['spearman_corr'] > 0 else "negative ↓"
                    print(f"  {row['gene']:15s}: FDR={row['fdr']:.4f}, r={row['spearman_corr']:.3f} ({direction}), "
                          f"mut_rate={row['mutation_rate']:.1%}")

        # Save results
        filename = f"{clinical_var}_gene_association.xlsx"
        results_df.to_excel(filename, index=False)
        print(f"✅ Results saved: {filename}")

        return results_df
    else:
        print("No significant associations found.")
        return None


# ====================
# 8. Batch analysis of all clinical variables (using improved function)
# ====================
print("\n" + "=" * 70)
print("Batch analysis of all clinical variables (improved method)")
print("=" * 70)

vars_to_analyze = [var for var in existing_vars if var != '基因检测类型']

print("\nCalculating mutation rates for all genes...")
mutation_rates_all = {}
for gene in gene_cols:
    mutation_rates_all[gene] = gene_data[gene].mean()

all_results = {}
for clinical_var in vars_to_analyze:
    print(f"\nProgress: {vars_to_analyze.index(clinical_var) + 1}/{len(vars_to_analyze)} - {clinical_var}")
    result_df = analyze_clinical_variable_improved(
        gene_data,
        patient_data_transposed,
        clinical_var,
        mutation_rates_all,
        gene_cols
    )
    if result_df is not None:
        all_results[clinical_var] = result_df

# ====================
# 9. Summary report
# ====================
print("\n" + "=" * 70)
print("Analysis Summary Report")
print("=" * 70)

print(f"\nAnalysis complete!")
print(f"• Number of patients: {len(patient_data_transposed)}")
print(f"• Number of genes: {len(gene_cols)}")
print(f"• Clinical variables analyzed: {len(existing_vars)}")

print(f"\nKey findings:")

summary_data = []
for clinical_var, result_df in all_results.items():
    if 'fdr' in result_df.columns:
        significant_count = len(result_df[result_df['fdr'] < 0.1])
        summary_data.append({
            'Clinical Variable': clinical_var,
            'Significant Genes (FDR<0.1)': significant_count,
            'Genes Analyzed': len(result_df)
        })
    elif 'p_value' in result_df.columns:
        significant_count = len(result_df[result_df['p_value'] < 0.05])
        summary_data.append({
            'Clinical Variable': clinical_var,
            'Significant Genes (p<0.05)': significant_count,
            'Genes Analyzed': len(result_df)
        })
    else:
        summary_data.append({
            'Clinical Variable': clinical_var,
            'Significant Genes': 0,
            'Genes Analyzed': len(result_df)
        })

if summary_data:
    summary_df = pd.DataFrame(summary_data)

    if 'Significant Genes (FDR<0.1)' in summary_df.columns:
        summary_df = summary_df.sort_values('Significant Genes (FDR<0.1)', ascending=False)
        sig_column = 'Significant Genes (FDR<0.1)'
    elif 'Significant Genes (p<0.05)' in summary_df.columns:
        summary_df = summary_df.sort_values('Significant Genes (p<0.05)', ascending=False)
        sig_column = 'Significant Genes (p<0.05)'
    else:
        summary_df = summary_df.sort_values('Significant Genes', ascending=False)
        sig_column = 'Significant Genes'

    print("\nNumber of significant genes per clinical variable:")
    print(summary_df.to_string(index=False))

    if sig_column in summary_df.columns and len(summary_df) > 0:
        top_vars = summary_df.head(5)
        print(f"\nTop 5 clinical variables with the most significant genes:")
        for idx, row in top_vars.iterrows():
            print(f"  {row['Clinical Variable']}: {row[sig_column]} significant genes (analyzed {row['Genes Analyzed']} genes)")

print(f"\nGenerated analysis files:")
print("gene_panel_comparison_analysis.xlsx")
for clinical_var in all_results.keys():
    print(f"{clinical_var}_gene_association.xlsx")

print(f"\n🚨 Summary of most significant associations (FDR < 0.1):")

# Collect top associations across all variables
top_associations = []
for clinical_var, result_df in all_results.items():
    if 'fdr' in result_df.columns and len(result_df) > 0:
        most_sig = result_df[result_df['fdr'] < 0.1].head(1)
        if len(most_sig) > 0:
            for idx, row in most_sig.iterrows():
                top_associations.append({
                    'clinical_var': clinical_var,
                    'gene': row['gene'],
                    'fdr': row['fdr'],
                    'effect_size': row.get('odds_ratio', row.get('spearman_corr', row.get('h_statistic', 0))),
                    'var_type': row.get('var_type', 'unknown')
                })

if top_associations:
    top_associations.sort(key=lambda x: x['fdr'])
    print("\nTop 10 gene–clinical variable associations (by FDR):")
    for i, assoc in enumerate(top_associations[:10], 1):
        effect_str = ""
        if assoc['var_type'] == 'binary' and 'odds_ratio' in assoc:
            direction = "↑" if assoc.get('odds_ratio', 1) > 1 else "↓"
            effect_str = f"OR={assoc.get('odds_ratio', 0):.2f}{direction}"
        elif assoc['var_type'] == 'continuous':
            direction = "positive" if assoc.get('spearman_corr', 0) > 0 else "negative"
            effect_str = f"r={assoc.get('spearman_corr', 0):.3f} ({direction})"
        elif assoc['var_type'] in ['categorical_small', 'categorical_large']:
            effect_str = f"H={assoc.get('h_statistic', 0):.2f}"

        print(f"  {i:2d}. {assoc['clinical_var']:15s} – {assoc['gene']:15s}: FDR={assoc['fdr']:.4f}, {effect_str}")

print(f"\n📊 Data quality assessment:")
print(f"• Overall mutation rate: {sum(mutation_rates_all.values()) / len(mutation_rates_all):.2%}")
print(f"• High‑frequency genes (>10%): {sum(1 for rate in mutation_rates_all.values() if rate > 0.1)}")
print(f"• Medium‑frequency genes (2‑10%): {sum(1 for rate in mutation_rates_all.values() if 0.02 <= rate <= 0.1)}")
print(f"• Low‑frequency genes (<2%): {sum(1 for rate in mutation_rates_all.values() if rate < 0.02)}")

print(f"\n✅ All analyses completed!")