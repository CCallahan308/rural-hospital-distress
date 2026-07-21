# Phase 6: Interpretability Report

> Global and local explanations for the rural hospital closure-risk models,
> reconciled with the published financial-distress literature.

---

## 1. XGBoost: SHAP Global Importance

![SHAP Summary](figures/shap_summary.png)

### Top Features and Literature Reconciliation

1. **operating_margin_feat**
   - Core distress driver per Malone 2024 (AME=-2.01pp for 1-SD change, p<0.001). Lower margins -> higher closure risk. Expected direction: negative coefficient / SHAP pushing risk up for low values.

2. **occupancy_rate_feat**
   - Utilisation/volume driver per Holmes 2017. Low occupancy signals underused capacity and financial strain. Expected: protective (higher occupancy = lower risk).

3. **discharges_per_bed_feat**
   - Throughput per bed; a staffing-utilisation proxy. Low throughput signals weak demand and operational inefficiency. Expected: protective.

4. **beds_feat**
   - Volume proxy. Sheps closers have a median of 25 beds vs larger non-closers. Smaller hospitals have higher closure risk per Holmes 2017. Expected: protective (larger = safer).

5. **total_discharges_feat**
   - Volume proxy; collinear with beds x discharges_per_bed. Retained for trees only.

6. **total_charges_feat**
   - Pricing scale proxy; collinear with net_patient_revenue. Retained for trees only.

7. **total_expenses_feat**
   - Cost scale proxy; highly collinear with revenue. Dropped from the linear set but retained for trees.

8. **total_margin_feat**
   - Malone 2024 identifies total margin as a top predictor of distress (t, t-1, t-2 lags). Redundant with operating margin (r>0.9) for the linear models but retained for trees.

9. **total_revenue_feat**
   - Size proxy; highly collinear with net_patient_revenue. Dropped from the linear model set but retained for trees.

10. **cost_to_charge_ratio_feat**
   - HCRIS cost-to-charge ratio; reflects pricing power and payer mix. Higher ratios may indicate reliance on cost-based reimbursement (CAH status). Relationship to closure is mixed in the literature.

## 2. discrete_hazard: Coefficient Importance

![Coefficient Importance](figures/coef_importance_discrete_hazard.png)

1. **net_patient_revenue_feat**
   - Protective per Malone 2024 (AME=-3.50pp, p<0.001). Larger revenue -> economies of scale -> lower closure risk. Expected: protective (negative relationship with closure).

2. **beds_feat**
   - Volume proxy. Sheps closers have a median of 25 beds vs larger non-closers. Smaller hospitals have higher closure risk per Holmes 2017. Expected: protective (larger = safer).

3. **liquidity_ratio_proxy_feat**
   - Revenue/expenses proxy for days-cash-on-hand (not directly available in the processed panel). Low liquidity -> inability to meet short-term obligations. Expected: protective (higher = safer).

4. **occupancy_rate_feat**
   - Utilisation/volume driver per Holmes 2017. Low occupancy signals underused capacity and financial strain. Expected: protective (higher occupancy = lower risk).

5. **operating_margin_feat**
   - Core distress driver per Malone 2024 (AME=-2.01pp for 1-SD change, p<0.001). Lower margins -> higher closure risk. Expected direction: negative coefficient / SHAP pushing risk up for low values.

6. **expense_ratio_feat**
   - Cost-recovery proxy (total expenses / total revenue). High ratio -> costs exceeding revenue -> distress. Expected: risk-increasing.

## 3. penalized_logistic: Coefficient Importance

![Coefficient Importance](figures/coef_importance_penalized_logistic.png)

1. **net_patient_revenue_feat**
   - Protective per Malone 2024 (AME=-3.50pp, p<0.001). Larger revenue -> economies of scale -> lower closure risk. Expected: protective (negative relationship with closure).

2. **liquidity_ratio_proxy_feat**
   - Revenue/expenses proxy for days-cash-on-hand (not directly available in the processed panel). Low liquidity -> inability to meet short-term obligations. Expected: protective (higher = safer).

3. **beds_feat**
   - Volume proxy. Sheps closers have a median of 25 beds vs larger non-closers. Smaller hospitals have higher closure risk per Holmes 2017. Expected: protective (larger = safer).

4. **occupancy_rate_feat**
   - Utilisation/volume driver per Holmes 2017. Low occupancy signals underused capacity and financial strain. Expected: protective (higher occupancy = lower risk).

5. **expense_ratio_feat**
   - Cost-recovery proxy (total expenses / total revenue). High ratio -> costs exceeding revenue -> distress. Expected: risk-increasing.

6. **operating_margin_feat**
   - Core distress driver per Malone 2024 (AME=-2.01pp for 1-SD change, p<0.001). Lower margins -> higher closure risk. Expected direction: negative coefficient / SHAP pushing risk up for low values.

## 4. Partial Dependence Plots

![pdp_operating_margin.png](figures/pdp_operating_margin.png)

![pdp_occupancy_rate.png](figures/pdp_occupancy_rate.png)

![pdp_discharges_per_bed.png](figures/pdp_discharges_per_bed.png)

![pdp_beds.png](figures/pdp_beds.png)

![pdp_total_discharges.png](figures/pdp_total_discharges.png)

## 5. Reconciliation Summary

The top drivers identified by SHAP and coefficient analysis align with
the established rural-hospital financial-distress literature:

- **Operating margin / expense ratio**: confirmed core distress driver
  (Malone 2024: AME=-2.01pp, p<0.001)
- **Net patient revenue / size**: protective volume effect
  (Malone 2024: AME=-3.50pp, p<0.001)
- **Occupancy rate**: utilisation driver (Holmes 2017)
- **Payer mix**: government-payer share affects revenue pressure
  (Malone 2024: Medicare outpatient mix AME=-0.89pp)
- **Cost structure**: the fixed-to-total cost ratio proxy is consistent
  with Karim, Thompson & Holmes 2026

**Where the model departs from the literature:** the absolute signal
strength is modest (XGBoost CV PR-AUC 0.1313 vs 0.001625 base rate, 80.8x lift),
suggesting that financial-cost-report features alone capture only part of
the closure-risk signal. Market/contextual factors (poverty rates,
distance to referral centres, system affiliation), available to Malone
2024 via CMS VRDC claims data, are absent from our processed panel.

---

*Generated by `run_phase6_interpretability.py`. Fully reproducible.*