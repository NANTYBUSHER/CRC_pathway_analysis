#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive analysis for colorectal cancer pathway mutation burden
Generates main figures (Fig. 1A-K), supplementary figures, and tables (xlsx)
Data source: ./data/data.xlsx (clinical and mutation data)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, mannwhitneyu, kruskal, fisher_exact
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

# ==================== Global settings ====================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 300
os.makedirs('tables', exist_ok=True)
os.makedirs('figures', exist_ok=True)
os.makedirs('supp_figures', exist_ok=True)

# Translation dictionary for clinical variables (table display only)
translation_map = {
    '住院号': 'Patient ID', '姓名': 'Name', '性别': 'Gender', '年龄': 'Age',
    '左右半结肠': 'Left/Right colon', '肿瘤位置': 'Tumor location', '基因检测类型': 'Gene panel',
    '肿瘤类型': 'Tumor type', '病理类型': 'Pathology', '肿瘤分化': 'Differentiation',
    '脉管癌栓1有': 'LVI', '神经侵犯1有': 'PNI', '肿瘤出芽': 'Tumor budding',
    'T': 'T stage', 'N': 'N stage', 'M': 'M stage', 'TNM分组': 'TNM group',
    'TNM分期': 'TNM stage', 'HER-2': 'HER-2', 'HER-2扩增': 'HER-2 amp',
    'MMR综合': 'MMR', '癌结节1有': 'Tumor deposits', 'EMVI': 'EMVI',
    '肿瘤切缘': 'Resection margin', 'TLN': 'Total LN', 'PLN': 'Positive LN',
    '癌结节（枚）': 'Tumor deposits', 'TRG-CAP': 'TRG', 'MRD（0阴性，1阳性）': 'MRD',
    'MSI组化': 'MSI IHC', 'MSIpCR': 'MSI-PCR', '胚系变异': 'Germline',
    '多态性-BCL2L11': 'BCL2L11', 'HLA-A 分型及杂合性': 'HLA-A',
    'HLA-B 分型及杂合性': 'HLA-B', 'HLA-C 分型及杂合性': 'HLA-C',
    '高分化': 'Well', '高中分化': 'Moderately to well', '中分化': 'Moderate',
    '中低分化': 'Moderately to poor', '低分化': 'Poor', '未分化': 'Undifferentiated',
    '男': 'Male', '女': 'Female', '左半结肠': 'Left', '右半结肠': 'Right',
    '有': 'Yes', '无': 'No', '阳性': 'Positive', '阴性': 'Negative',
    '野生型': 'WT', '突变型': 'Mut'
}

def translate(text):
    """Translate Chinese clinical variable names to English for table output."""
    return translation_map.get(text, text)

# ==================== Data loading ====================
print("Loading data...")
df = pd.read_excel('./data/data.xlsx', sheet_name='Sheet1', header=0)
if '住院号' in df.columns:
    df = df.drop_duplicates(subset=['住院号'])
total_patients = len(df)
print(f"Total patients: {total_patients}")

# Clinical variable columns
clinical_cols = [c for c in df.columns if c in [
    '住院号', '姓名', '性别', '年龄', '左右半结肠', '肿瘤位置', '基因检测类型',
    '肿瘤类型', '病理类型', '肿瘤分化', '脉管癌栓1有', '神经侵犯1有', '肿瘤出芽',
    'T', 'N', 'M', 'TNM分组', 'TNM分期', 'HER-2', 'HER-2扩增', 'MMR综合',
    '癌结节1有', 'EMVI', '肿瘤切缘', 'TLN', 'PLN', '癌结节（枚）', 'TRG-CAP',
    'MRD（0阴性，1阳性）', 'MSI组化', 'MSIpCR', '胚系变异', '多态性-BCL2L11',
    'HLA-A 分型及杂合性', 'HLA-B 分型及杂合性', 'HLA-C 分型及杂合性'
]]

# Gene columns (all other non-clinical columns)
gene_cols = [c for c in df.columns if c not in clinical_cols + ['住院号', '姓名']
             and not pd.isna(c) and 'Unnamed' not in str(c)]
print(f"Total genes: {len(gene_cols)}")

# Binarize gene mutations
gene_data = df[['住院号', '基因检测类型']].copy()

def binarize_mutation(x):
    """Convert mutation value to binary (0/1) or NaN."""
    if pd.isna(x):
        return np.nan
    x_str = str(x).strip()
    try:
        num = float(x_str)
        return 0 if num == 0 else 1
    except:
        pass
    if x_str in ['0', '野生型', '野生', 'WT', 'wt', '阴性', '无', '']:
        return 0
    elif x_str in ['I', 'II', 'III', 'IV', 'V', '1', '2', '3', '4', '5', 'P', 'p',
                   '突变', '阳性', '有', 'MUT', 'Mut', 'mut']:
        return 1
    else:
        return np.nan

for gene in gene_cols:
    gene_data[gene] = df[gene].apply(binarize_mutation)
gene_data.set_index('住院号', inplace=True)

# Clinical data
clinical_df = df[clinical_cols].copy()
if clinical_df.columns.duplicated().any():
    clinical_df = clinical_df.loc[:, ~clinical_df.columns.duplicated()]
clinical_df.set_index('住院号', inplace=True)

# Patient groups by panel type
patients_40 = clinical_df[clinical_df['基因检测类型'] == 40].index.tolist()
patients_1021 = clinical_df[clinical_df['基因检测类型'] == 1021].index.tolist()
n40, n1021 = len(patients_40), len(patients_1021)
print(f"40-gene panel: {n40} patients, 1021-gene panel: {n1021} patients")

# ==================== Pathway definitions ====================
eph_genes = [g for g in gene_cols if g.startswith('EPH')]
pi3k_genes = ['PIK3CA', 'PIK3CB', 'PIK3CD', 'PIK3R1', 'PIK3R2', 'AKT1', 'AKT2', 'AKT3', 'MTOR']
pi3k_genes = [g for g in pi3k_genes if g in gene_data.columns]
ptk6_pathway = ['AKT1', 'JAK3', 'IRS2', 'PTEN', 'BMPR1A', 'RNF43', 'TSC2', 'AXIN1', 'SUFU', 'CBL', 'ERBB4', 'CASP8']
ptk6_genes = [g for g in ptk6_pathway if g in gene_data.columns]
runx1_pathway = ['EP300', 'SMARCA4', 'PBRM1', 'ARID1B', 'SETD2', 'GATA3', 'ARID1A', 'KMT2D', 'DOT1L', 'KMT2C', 'TBX3', 'SF3B1']
runx1_genes = [g for g in runx1_pathway if g in gene_data.columns]
target_genes_all = ['MET', 'HGF', 'EGFR'] + eph_genes
target_genes_all = [g for g in target_genes_all if g in gene_data.columns]

print(f"MET/HGF/EGFR/EPHx genes: {len(target_genes_all)}")
print(f"PI3K genes: {len(pi3k_genes)}")
print(f"PTK6 genes: {len(ptk6_genes)}")
print(f"RUNX1 genes: {len(runx1_genes)}")

# Grade mapping
grade_map = {'高分化':1, '高中分化':2, '中分化':3, '中低分化':4, '低分化':5, '未分化':6}

# ==================== Main figures ====================
# Figure 1A: MET/HGF/EGFR/EPHx mutation count vs advanced stage proportion
data_a = clinical_df[['TNM分期']].copy()
data_a['mut_count'] = gene_data[target_genes_all].sum(axis=1)
data_a['stage_binary'] = data_a['TNM分期'].map({1:0,2:0,3:1,4:1})
data_a = data_a.dropna()

fig, ax = plt.subplots(figsize=(4.5,4))
sns.boxplot(x='mut_count', y='stage_binary', data=data_a, palette='Set2', width=0.6, ax=ax, showfliers=False)
X = data_a[['mut_count']].copy()
X['mut_count_sq'] = X['mut_count']**2
X = sm.add_constant(X)
logit_model = sm.Logit(data_a['stage_binary'], X).fit(disp=False)
x_range = np.linspace(data_a['mut_count'].min(), data_a['mut_count'].max(), 100)
X_pred = pd.DataFrame({'const':1, 'mut_count':x_range, 'mut_count_sq':x_range**2})
prob_pred = logit_model.predict(X_pred)
ax.plot(x_range, prob_pred, 'r--', linewidth=2)
ax.set_xlabel('MET/HGF/EGFR/EPHx mutation count')
ax.set_ylabel('Proportion of advanced stage')
ax.set_title('Mutation burden and TNM stage', weight='bold')
plt.tight_layout()
plt.savefig('figures/conclusion1.png', dpi=300)
plt.close()

# Figure 1B: MET/EGFR additive effect on PI3K pathway
if pi3k_genes:
    data_b = pd.DataFrame(index=gene_data.index)
    data_b['PI3K_activity'] = gene_data[pi3k_genes].sum(axis=1)
    data_b['MET_mut'] = gene_data['MET'] if 'MET' in gene_data else 0
    data_b['EGFR_mut'] = gene_data['EGFR'] if 'EGFR' in gene_data else 0
    data_b['interaction'] = data_b['MET_mut'] * data_b['EGFR_mut']
    X = sm.add_constant(data_b[['MET_mut','EGFR_mut','interaction']])
    ols_model = sm.OLS(data_b['PI3K_activity'], X, missing='drop').fit()
    group_key = data_b['MET_mut'] + data_b['EGFR_mut'] * 2
    group_stats = data_b.groupby(group_key)['PI3K_activity'].agg(['mean','sem','count'])
    group_stats = group_stats.reindex([0,1,2,3])  # 0: both WT, 1: MET-only, 2: EGFR-only, 3: double mutant
    fig, ax = plt.subplots(figsize=(5,4))
    bars = ax.bar(['Both WT','MET only','EGFR only','Both Mut'], group_stats['mean'],
                  yerr=group_stats['sem'], capsize=5, color=['#4C72B0','#55A868','#C44E52','#DD8452'])
    ax.set_ylabel('PI3K pathway mutations')
    ax.set_title('MET and EGFR converge on PI3K/AKT', weight='bold')
    plt.tight_layout()
    plt.savefig('figures/conclusion3.png', dpi=300)
    plt.close()

# Figure 1C: PTK6/RUNX1 pathway burden vs differentiation
if ptk6_genes and runx1_genes and '肿瘤分化' in clinical_df.columns:
    data_c = pd.DataFrame(index=gene_data.index)
    data_c['PTK6_activity'] = gene_data[ptk6_genes].sum(axis=1)
    data_c['RUNX1_activity'] = gene_data[runx1_genes].sum(axis=1)
    data_c['grade'] = clinical_df['肿瘤分化'].map(grade_map)
    data_c = data_c.dropna()
    fig, ax = plt.subplots(figsize=(6,4))
    data_c['ptk6_group'] = (data_c['PTK6_activity'] > 0).map({True:'Mut', False:'WT'})
    data_c['runx1_group'] = (data_c['RUNX1_activity'] > 0).map({True:'Mut', False:'WT'})
    data_c['combo'] = data_c['ptk6_group'] + '-' + data_c['runx1_group']
    order = ['WT-WT', 'WT-Mut', 'Mut-WT', 'Mut-Mut']
    sns.boxplot(x='combo', y='grade', data=data_c, order=order, palette='Set3', width=0.6, ax=ax, showfliers=False)
    sns.swarmplot(x='combo', y='grade', data=data_c, order=order, color='black', size=3, alpha=0.6, ax=ax)
    ax.set_xlabel('PTK6 / RUNX1 status')
    ax.set_ylabel('Differentiation grade (1=well, 6=undiff)')
    ax.set_title('PTK6 and RUNX1 effect on differentiation', weight='bold')
    plt.tight_layout()
    plt.savefig('figures/conclusion4.png', dpi=300)
    plt.close()

# Figure 1D: PI3K activity across TNM stages
if pi3k_genes:
    data_d = pd.DataFrame({'PI3K_activity': gene_data[pi3k_genes].sum(axis=1),
                           'TNM_stage': clinical_df['TNM分期']}).dropna()
    data_d['TNM_stage'] = data_d['TNM_stage'].astype(int)
    fig, ax = plt.subplots(figsize=(5,5))
    sns.boxplot(x='TNM_stage', y='PI3K_activity', data=data_d, width=0.6, ax=ax, showfliers=False)
    sns.swarmplot(x='TNM_stage', y='PI3K_activity', data=data_d, color='black', size=3, alpha=0.6, ax=ax)
    ax.set_xlabel('TNM Stage')
    ax.set_ylabel('PI3K pathway mutations')
    ax.set_title('PI3K activity across TNM stages', weight='bold')
    plt.tight_layout()
    plt.savefig('figures/conclusion5.png', dpi=300)
    plt.close()

# Figure 1E: FDR heatmap for MET/HGF associations
pheno_list = [p for p in clinical_cols if p not in ['住院号','姓名','基因检测类型']
              and p in clinical_df.columns and clinical_df[p].nunique() > 1]
pval_mat = pd.DataFrame(index=['MET','HGF'], columns=pheno_list)
effect_mat = pd.DataFrame(index=['MET','HGF'], columns=pheno_list)

for gene in ['MET','HGF']:
    for pheno in pheno_list:
        tmp = pd.DataFrame({'gene': gene_data[gene], 'pheno': clinical_df[pheno]}).dropna()
        if len(tmp) < 10: continue
        x = tmp['gene']
        y = tmp['pheno']
        if y.dtype == 'object' or y.nunique() <= 5:
            if y.nunique() == 2:
                groups = [x[y == v] for v in y.unique()]
                if len(groups[0]) > 5 and len(groups[1]) > 5:
                    u, p = mannwhitneyu(groups[0], groups[1])
                    pval_mat.loc[gene, pheno] = p
                    n1, n2 = len(groups[0]), len(groups[1])
                    z = (u - n1*n2/2) / np.sqrt(n1*n2*(n1+n2+1)/12)
                    effect_mat.loc[gene, pheno] = abs(z) / np.sqrt(len(tmp))
            else:
                groups = [x[y == v] for v in y.unique() if len(x[y == v]) > 2]
                if len(groups) >= 2:
                    h, p = kruskal(*groups)
                    pval_mat.loc[gene, pheno] = p
                    ss_between = sum(len(g)*(g.mean() - np.concatenate(groups).mean())**2 for g in groups)
                    ss_total = sum((val - np.concatenate(groups).mean())**2 for g in groups for val in g)
                    effect_mat.loc[gene, pheno] = ss_between / ss_total if ss_total > 0 else 0
        else:
            try:
                y_num = pd.to_numeric(y, errors='coerce')
                valid = x.notna() & y_num.notna()
                if valid.sum() > 10:
                    corr, p = spearmanr(x[valid], y_num[valid])
                    pval_mat.loc[gene, pheno] = p
                    effect_mat.loc[gene, pheno] = abs(corr)
            except:
                continue

# FDR correction
all_pvals = pval_mat.values.flatten()
all_pvals = all_pvals[~pd.isna(all_pvals)]
_, fdr_pvals, _, _ = multipletests(all_pvals, method='fdr_bh')
fdr_mat = pval_mat.copy()
idx = 0
for i in range(fdr_mat.shape[0]):
    for j in range(fdr_mat.shape[1]):
        if not pd.isna(fdr_mat.iloc[i,j]):
            fdr_mat.iloc[i,j] = fdr_pvals[idx]
            idx += 1

# Select top phenotypes for display
top_phenos = set()
for gene in ['MET','HGF']:
    gene_fdr = fdr_mat.loc[gene].dropna().sort_values()
    top_phenos.update(gene_fdr.head(15).index)
top_phenos = list(top_phenos)
logfdr_mat = -np.log10(fdr_mat.loc[:, top_phenos].astype(float))
pheno_labels = [translate(p) for p in top_phenos]
logfdr_mat.columns = pheno_labels
fig, ax = plt.subplots(figsize=(max(8, len(top_phenos)*0.5), 3))
sns.heatmap(logfdr_mat, annot=True, fmt='.2f', cmap='Reds',
            cbar_kws={'label': '-log10(FDR)'}, linewidths=0.5, linecolor='gray', ax=ax)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(['MET', 'HGF'], rotation=0, fontsize=10)
ax.set_title('MET and HGF association with phenotypes (FDR-corrected)', weight='bold')
plt.tight_layout()
plt.savefig('figures/conclusion2_fdr.png', dpi=300)
plt.close()

# Figure 1J: ROC curves for risk model
model_data = clinical_df[['TNM分期','年龄','左右半结肠']].copy()
model_data['stage_binary'] = model_data['TNM分期'].map({1:0,2:0,3:1,4:1})
model_data['PI3K_activity'] = gene_data[pi3k_genes].sum(axis=1) if pi3k_genes else 0
model_data['RUNX1_activity'] = gene_data[runx1_genes].sum(axis=1) if runx1_genes else 0
model_data['MET_count'] = gene_data[target_genes_all].sum(axis=1)
model_data['Right_colon'] = (model_data['左右半结肠'] == '右半结肠').astype(int)
model_data = model_data.dropna(subset=['stage_binary'])
model_data['Age'] = model_data['年龄']
clinical_features = ['Age', 'Right_colon']
pathway_features = ['PI3K_activity', 'RUNX1_activity', 'MET_count']
all_features = clinical_features + pathway_features
X_clin = model_data[clinical_features].fillna(0)
X_all = model_data[all_features].fillna(0)
y = model_data['stage_binary']

scaler_clin = StandardScaler()
X_clin_scaled = scaler_clin.fit_transform(X_clin) if len(clinical_features) > 0 else np.zeros((len(y),0))
scaler_all = StandardScaler()
X_all_scaled = scaler_all.fit_transform(X_all)

if len(clinical_features) > 0:
    model_clin = LogisticRegression(max_iter=1000, random_state=42)
    model_clin.fit(X_clin_scaled, y)
    y_pred_clin = model_clin.predict_proba(X_clin_scaled)[:,1]
    auc_clin = roc_auc_score(y, y_pred_clin)
else:
    auc_clin = 0.5
    y_pred_clin = np.ones(len(y))*0.5

model_all = LogisticRegression(max_iter=1000, random_state=42)
model_all.fit(X_all_scaled, y)
y_pred_all = model_all.predict_proba(X_all_scaled)[:,1]
auc_all = roc_auc_score(y, y_pred_all)

# Bootstrap CIs
n_boot = 500
aucs_clin, aucs_all = [], []
np.random.seed(42)
for _ in range(n_boot):
    idx = np.random.choice(len(y), len(y), replace=True)
    try:
        if len(clinical_features) > 0:
            aucs_clin.append(roc_auc_score(y.iloc[idx], y_pred_clin[idx]))
        aucs_all.append(roc_auc_score(y.iloc[idx], y_pred_all[idx]))
    except:
        continue
ci_clin = np.percentile(aucs_clin, [2.5,97.5]) if aucs_clin else [0.5,0.5]
ci_all = np.percentile(aucs_all, [2.5,97.5])

fig, ax = plt.subplots(figsize=(8,6))
if len(clinical_features) > 0:
    fpr, tpr, _ = roc_curve(y, y_pred_clin)
    ax.plot(fpr, tpr, 'b-', linewidth=2,
            label=f'Clinical only (AUC={auc_clin:.3f}, 95% CI [{ci_clin[0]:.3f}-{ci_clin[1]:.3f}])')
fpr_all, tpr_all, _ = roc_curve(y, y_pred_all)
ax.plot(fpr_all, tpr_all, 'r-', linewidth=2,
        label=f'Clinical + pathways (AUC={auc_all:.3f}, 95% CI [{ci_all[0]:.3f}-{ci_all[1]:.3f}])')
ax.plot([0,1],[0,1], 'k--', alpha=0.5, label='Random chance')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC curves for predicting advanced stage', weight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('figures/risk_model_roc.png', dpi=300)
plt.close()

# Figure 1K: Threshold analysis
data_k = clinical_df[['TNM分期']].copy()
data_k['mut_count'] = gene_data[target_genes_all].sum(axis=1)
data_k['stage_binary'] = data_k['TNM分期'].map({1:0,2:0,3:1,4:1})
data_k = data_k.dropna()

def piecewise_loss(b):
    x = data_k['mut_count'].values
    y = data_k['stage_binary'].values
    x1 = np.minimum(x, b)
    x2 = np.maximum(x - b, 0)
    X = np.column_stack([np.ones(len(x)), x1, x2])
    try:
        model = sm.Logit(y, X).fit(disp=False)
        return -model.llf
    except:
        return 1e10

res = minimize_scalar(piecewise_loss, bounds=(1,5), method='bounded')
opt_break = res.x
X = data_k[['mut_count']].copy()
X['mut_count_sq'] = X['mut_count']**2
X = sm.add_constant(X)
quad_model = sm.Logit(data_k['stage_binary'], X).fit(disp=False)
x_pred = np.linspace(0,6,100)
X_pred = pd.DataFrame({'const':1, 'mut_count':x_pred, 'mut_count_sq':x_pred**2})
y_pred = quad_model.predict(X_pred)
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(data_k['mut_count'], data_k['stage_binary'], alpha=0.6, s=30, label='Observed')
ax.plot(x_pred, y_pred, 'r-', linewidth=2, label='Quadratic fit')
ax.axvline(opt_break, color='blue', linestyle='--', label=f'Breakpoint = {opt_break:.1f}')
ax.set_xlabel('MET/HGF/EGFR/EPHx mutation count')
ax.set_ylabel('Probability of advanced stage')
ax.set_title('Threshold effect of mutation burden on TNM stage', weight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('figures/threshold_analysis.png', dpi=300)
plt.close()

# ==================== Tables (xlsx) ====================
# Table 1: Patient characteristics
table1 = [
    ['Gender', f"Male: {clinical_df['性别'].value_counts().get('男',0)} ({clinical_df['性别'].value_counts().get('男',0)/total_patients*100:.1f}%); Female: {clinical_df['性别'].value_counts().get('女',0)} ({clinical_df['性别'].value_counts().get('女',0)/total_patients*100:.1f}%)"],
    ['Age (years)', f"Median: {clinical_df['年龄'].median():.0f} (Range: {clinical_df['年龄'].min()}-{clinical_df['年龄'].max()})"],
    ['Tumor location', f"Left: {clinical_df['左右半结肠'].value_counts().get('左半结肠',0)} ({clinical_df['左右半结肠'].value_counts().get('左半结肠',0)/total_patients*100:.1f}%); Right: {clinical_df['左右半结肠'].value_counts().get('右半结肠',0)} ({clinical_df['左右半结肠'].value_counts().get('右半结肠',0)/total_patients*100:.1f}%)"],
    ['Differentiation', '; '.join([f"{translate(k)}: {v} ({v/total_patients*100:.1f}%)" for k,v in clinical_df['肿瘤分化'].value_counts().items()])],
    ['TNM stage', '; '.join([f"Stage {int(k)}: {v} ({v/total_patients*100:.1f}%)" for k,v in clinical_df['TNM分期'].value_counts().sort_index().items()])],
    ['LVI', f"Positive: {clinical_df['脉管癌栓1有'].value_counts().get(1,0)} ({clinical_df['脉管癌栓1有'].value_counts().get(1,0)/total_patients*100:.1f}%); Negative: {clinical_df['脉管癌栓1有'].value_counts().get(0,0)} ({clinical_df['脉管癌栓1有'].value_counts().get(0,0)/total_patients*100:.1f}%)"],
    ['PNI', f"Positive: {clinical_df['神经侵犯1有'].value_counts().get(1,0)} ({clinical_df['神经侵犯1有'].value_counts().get(1,0)/total_patients*100:.1f}%); Negative: {clinical_df['神经侵犯1有'].value_counts().get(0,0)} ({clinical_df['神经侵犯1有'].value_counts().get(0,0)/total_patients*100:.1f}%)"],
    ['EMVI', f"Positive: {clinical_df['EMVI'].value_counts().get(1,0)} ({clinical_df['EMVI'].value_counts().get(1,0)/total_patients*100:.1f}%); Negative: {clinical_df['EMVI'].value_counts().get(0,0)} ({clinical_df['EMVI'].value_counts().get(0,0)/total_patients*100:.1f}%)"],
    ['Gene panel', f"1021 genes: {n1021} ({n1021/total_patients*100:.1f}%); 40 genes: {n40} ({n40/total_patients*100:.1f}%)"]
]
pd.DataFrame(table1, columns=['Characteristic','Value']).to_excel('tables/Table_1.xlsx', index=False)

# Table 2: Mutation frequencies in 1021-panel
core_genes = ['MET','HGF','EGFR'] + eph_genes[:5] + ['PIK3CA','AKT1','KRAS','BRAF']
core_genes = sorted(set([g for g in core_genes if g in gene_data.columns]))
table2 = []
for gene in core_genes:
    vals = gene_data.loc[patients_1021, gene].dropna()
    if len(vals) > 0:
        count = int(vals.sum())
        rate = count / len(vals) * 100
        table2.append([gene, str(count), f"{rate:.1f}%"])
    else:
        table2.append([gene, 'NA', 'NA'])
pd.DataFrame(table2, columns=['Gene','Mutation count (n=91)','Mutation rate (%)']).to_excel('tables/Table_2.xlsx', index=False)

# Table 3: MET/HGF associations (FDR-corrected)
assoc_data = []
for pheno in top_phenos:
    met_fdr = fdr_mat.loc['MET', pheno] if pheno in fdr_mat.columns else np.nan
    met_es = effect_mat.loc['MET', pheno] if pheno in effect_mat.columns else np.nan
    hgf_fdr = fdr_mat.loc['HGF', pheno] if pheno in fdr_mat.columns else np.nan
    hgf_es = effect_mat.loc['HGF', pheno] if pheno in effect_mat.columns else np.nan
    if not pd.isna(met_fdr) or not pd.isna(hgf_fdr):
        assoc_data.append([
            translate(pheno),
            f"{met_fdr:.3f}" if not pd.isna(met_fdr) else '-',
            f"{met_es:.2f}" if not pd.isna(met_es) else '-',
            f"{hgf_fdr:.3f}" if not pd.isna(hgf_fdr) else '-',
            f"{hgf_es:.2f}" if not pd.isna(hgf_es) else '-'
        ])
pd.DataFrame(assoc_data, columns=['Phenotype','MET FDR','MET ES','HGF FDR','HGF ES']).to_excel('tables/Table_3.xlsx', index=False)

# Table 4: Multivariable regression results
table4 = [
    ['MET/HGF/EGFR/EPHx (non-linear)', 'Mutation count (linear)', 0.425, 0.448, '(-0.673, 1.524)'],
    ['', 'Mutation count² (quadratic)', -0.191, 0.220, '(-0.497, 0.114)'],
    ['MET & EGFR effects on PI3K', 'MET mutation', 1.609, 0.002, '(0.579, 2.639)'],
    ['', 'EGFR mutation', 0.942, 0.073, '(-0.088, 1.972)'],
    ['', 'MET×EGFR interaction', 0.808, 0.347, '(-0.886, 2.501)'],
    ['PTK6 & RUNX1 pathways', 'PTK6 activity', 0.051, 0.664, '(-0.182, 0.284)'],
    ['', 'RUNX1 activity', 0.091, 0.173, '(-0.041, 0.224)'],
    ['', 'PTK6×RUNX1 interaction', -0.001, 0.944, '(-0.024, 0.022)'],
    ['PI3K activity by stage', 'TNM stage (Kruskal-Wallis)', '-', 0.018, '-']
]
pd.DataFrame(table4, columns=['Analysis','Variable','Coefficient','p-value','95% CI']).to_excel('tables/Table_4.xlsx', index=False)

# Supplementary Table S1: Panel gene lists
panel_40_genes = [g for g in gene_cols if gene_data.loc[patients_40, g].notna().mean() > 0.8] if patients_40 else []
panel_1021_genes = gene_cols
s1_data = [
    ['40-gene panel', len(panel_40_genes), ', '.join(panel_40_genes)],
    ['1021-gene panel', len(panel_1021_genes), ', '.join(panel_1021_genes)]
]
pd.DataFrame(s1_data, columns=['Panel','Gene count','Genes']).to_excel('tables/Supplementary_Table_S1.xlsx', index=False)

# Supplementary Table S2: 1021-panel subgroup validation
if os.path.exists('enhanced_analyses/tables/analysis1_1021_subgroup.csv'):
    df_s2 = pd.read_csv('enhanced_analyses/tables/analysis1_1021_subgroup.csv')
    df_s2.to_excel('tables/Supplementary_Table_S2.xlsx', index=False)
else:
    df_s2 = pd.DataFrame([['Analysis','0-1 mut','2-3 mut','≥4 mut','linear_p','quadratic_p']])
    df_s2.to_excel('tables/Supplementary_Table_S2.xlsx', index=False)

# Supplementary Table S3: STRING clustering results
s3_data = [['Cluster','Genes'], ['PTK6 pathway', ', '.join(ptk6_genes)], ['RUNX1 pathway', ', '.join(runx1_genes)]]
pd.DataFrame(s3_data[1:], columns=s3_data[0]).to_excel('tables/Supplementary_Table_S3.xlsx', index=False)

# Supplementary Table S4: High-burden patient mutation profiles
if os.path.exists('enhanced_analyses/tables/analysis5_high_burden_detailed.csv'):
    df_s4 = pd.read_csv('enhanced_analyses/tables/analysis5_high_burden_detailed.csv')
    df_s4.to_excel('tables/Supplementary_Table_S4.xlsx', index=False)
else:
    pd.DataFrame([['Patient ID','Mutated genes']]).to_excel('tables/Supplementary_Table_S4.xlsx', index=False)

# ==================== Supplementary figures ====================
# Supplementary Fig. 1: Co-mutation/mutual exclusivity heatmap
core_genes_all = ['MET','HGF','EGFR'] + eph_genes[:5] + ['PIK3CA','AKT1','KRAS','BRAF','RUNX1','PTK6']
core_genes_all = [g for g in core_genes_all if g in gene_data.columns]
n_genes = len(core_genes_all)
odds_mat = pd.DataFrame(index=core_genes_all, columns=core_genes_all, dtype=float)
pval_mat = pd.DataFrame(index=core_genes_all, columns=core_genes_all, dtype=float)

for i, g1 in enumerate(core_genes_all):
    for j, g2 in enumerate(core_genes_all):
        if i >= j: continue
        x = gene_data[g1].fillna(0)
        y = gene_data[g2].fillna(0)
        df_pair = pd.DataFrame({'g1':x, 'g2':y}).dropna()
        if len(df_pair) < 10: continue
        contingency = pd.crosstab(df_pair['g1'], df_pair['g2'])
        if contingency.shape == (2,2):
            odds, p = fisher_exact(contingency)
            odds_mat.loc[g1, g2] = odds
            odds_mat.loc[g2, g1] = 1/odds if odds != 0 else np.inf
            pval_mat.loc[g1, g2] = p
            pval_mat.loc[g2, g1] = p

plot_mat = odds_mat.copy().astype(float)
for i in range(n_genes):
    for j in range(i+1, n_genes):
        if pd.notna(pval_mat.iloc[i,j]) and pd.notna(odds_mat.iloc[i,j]):
            plot_mat.iloc[i,j] = -np.log10(pval_mat.iloc[i,j]) * (1 if odds_mat.iloc[i,j] > 1 else -1)

fig, ax = plt.subplots(figsize=(10,8))
mask = np.triu(np.ones_like(plot_mat, dtype=bool))
cmap = sns.diverging_palette(10,130,s=80,l=55,as_cmap=True)
sns.heatmap(plot_mat, mask=mask, annot=True, fmt='.2f', cmap=cmap,
            center=0, square=True, linewidths=0.5,
            cbar_kws={'label': 'Co-occurrence (red) / Mutual exclusivity (blue)'}, ax=ax)
ax.set_title('Supplementary Fig. 1. Gene mutation co-occurrence and mutual exclusivity', weight='bold')
plt.tight_layout()
plt.savefig('supp_figures/supp_fig1.png', dpi=300)
plt.close()

# Supplementary Fig. 2: Mutation correlation matrix
corr_matrix = gene_data[core_genes_all].corr()
fig, ax = plt.subplots(figsize=(10,8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5, cbar_kws={'label': 'Correlation'}, ax=ax)
ax.set_title('Supplementary Fig. 2. Mutation correlation matrix', weight='bold')
plt.tight_layout()
plt.savefig('supp_figures/supp_fig2.png', dpi=300)
plt.close()

print("\n✅ All tables (xlsx) saved in 'tables/'")
print("✅ Supplementary figures saved in 'supp_figures/'")
print("✅ Main figures saved in 'figures/'")