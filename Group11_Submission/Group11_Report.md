# What Hazards Should We Check First in Product Design?

**Group 11 · STAT 4073 Data Mining · Course Project 2 · Fall 2026**

## 1. Motivation

A power bank is something we take to class without a second thought. Then we heard that one had exploded on campus. What could its designers have checked before it went on sale? That question led us to RECALL-MM and the public recall notices of the U.S. Consumer Product Safety Commission (CPSC). We wanted to use these records to choose **two hazards to check first** and find examples of what failed.

## 2. Related work and our approach

Bolaños et al. built RECALL-MM from CPSC notices and used GPT-4o to add structured labels and visual descriptions. They used Sentence-BERT and t-SNE to explore similar recall descriptions and product names, and tested hazard prediction from images. We checked the notice IDs against CPSC records, tested a two-hazard shortlist on held-out notices, and used the recall wording to trace patterns to specific parts. [Bolaños et al., 2025](https://arxiv.org/abs/2503.23213) · [Released dataset](https://github.com/dianabolanos/RECALL-MM)

Collier and colleagues found that language models could suggest failure modes, while safety professionals also spotted errors and overly general advice. This gave us another reason to check concrete failure mechanisms against the official notices. [Collier et al., 2025](https://doi.org/10.1111/risa.14351)

## 3. Data and preprocessing

The source file had **6,874 rows and 6,464 distinct source IDs**. We ranked CPSC matches by text similarity (TF-IDF) and date, then reviewed ambiguous cases. Three rows with source ID 1177 matched three distinct notices. Two Tern bicycle rows matched one notice, 13-231, so we merged them and kept both appearances. We standardized formats and label spelling, set aside 38 unresolved rows and one settlement release, and consolidated 6,835 matched rows into **6,637 official notices** from 2000–2024. [CPSC recall database](https://www.cpsc.gov/Recalls)

The prediction inputs were product category, product name, and the cleaned visual product description. The target was the dataset's hazard classification. The cleaned data had 11 product categories and 11 hazard labels, including a separate “Other” in each field. We used recall descriptions to investigate failures later, since they often state the hazard directly.

## 4. Patterns in past recalls

**Apriori.** Each notice contributed its product category and hazard tags. We kept pairs that appeared together in at least 30 notices, giving 46 candidate rules. We screened for at least 20% confidence and lift above 1, then kept the highest-lift specific hazard per category. Confidence is the hazard share in that category. Lift divides it by the overall hazard share. For example, CRASH appeared in **352/769 transportation recalls (45.8%)**, compared with **427/6,637 (6.4%)** overall. That gives a lift of **7.11**. All 11 representative rules were selected in each of five training rounds and had above-average label shares in their corresponding held-out folds. [Agrawal and Srikant, 1994](https://www.vldb.org/conf/1994/P487.PDF)

**Bicycle subgroup.** We checked the transportation notices whose official product names contained *bicycle* or *bicycles*. They made up **200 of 769** transportation notices and accounted for **136 of 172** FALLING labels. Excluding them lowered the category’s FALLING share from **22.4% to 6.3%** and raised its FIRE share from **20.2% to 26.9%**. This showed how one product type could change which hazards stood out in a broad category.

**K-means.** We used all **6,413 notices** with usable names and appearance descriptions. We converted those two fields into Sentence-BERT vectors and used PCA to reduce them to 48 dimensions. We compared 6, 9, 12, and 15 clusters on the full collection. Fifteen had the highest silhouette score (**0.125**), indicating that the groups still overlapped. We then looked at the hazard labels in each group. In the bicycle-related cluster, **200 of 376 (53.2%)** had a FALLING label, compared with **1,005 of 6,413 (15.7%)** overall. That concentration gives us a place to look for past bicycle fall cases. [Reimers and Gurevych, 2019](https://aclanthology.org/D19-1410/)

## 5. Predicting a two-hazard shortlist

For the main comparison, we used five folds and kept notices with matching official names or confirmed links in the same fold. Category frequency picked the most common training label for the category. Its Hit@1 was **47.58%**, and the highest-lift Apriori rule reached **46.29%**. The second category-frequency suggestion added **1,368** matches. A third added **703** more. We used two labels to keep the checklist short. **Hit@2** is the share of notices where either suggestion matches a reference label.

We used TF-IDF to represent names and appearance text. The Gini tree and XGBoost used 32 PCA components per text field, plus the same category indicators. kNN pooled labels from similar notices, while logistic regression learned which text features helped predict each label. With the same logistic model and folds, adding the name raised Hit@2 from **68.31% to 80.23%**. Adding appearance raised it again to **81.59%**. [Chen and Guestrin, 2016](https://arxiv.org/abs/1603.02754)

| Method | Matched notices out of 6,637 | Five-fold Hit@2 |
|---|---:|---:|
| Category frequency | 4,526 | 68.19% |
| Gini decision tree | 4,672 | 70.39% |
| kNN | 5,275 | 79.48% |
| Logistic regression | 5,415 | 81.59% |
| XGBoost | 5,125 | 77.22% |
| 75/25 soft vote | **5,419** | **81.65%** |

XGBoost recovered **1,579 of 1,649 FIRE** labels. The soft vote led on CRASH, and logistic regression led on IMPACT. The soft vote combined 75% logistic regression and 25% XGBoost scores. It added only **four matches** over logistic regression, so the improvement on the overall shortlist was small.

## 6. From hazard labels to design checks

We used TF-IDF to find words and phrases worth counting and removed generic wording such as “posing a fall hazard.” First, Apriori checked how an appearance term and a reference hazard co-occurred within a category, requiring at least 20 joint notices. We then kept the category and hazard fixed and sought recall terms with at least 12 joint notices and a difference of at least 15 percentage points between the groups with and without the appearance term. The paired comparisons used 6,434 notices with both text fields.

- **Hood drawstrings.** Within clothing recalls, CHOKING appeared in **87/113** notices mentioning drawstrings in the appearance text, compared with **112/303** without the term. Among those CHOKING recalls, the recall text mentioned both a hood and drawstring in **70/87** versus **13/112**. The official example describes how a hood cord can snag and tighten around a child’s neck. Check where the cord can catch. [CPSC 20-018](https://www.cpsc.gov/Recalls/2020/Hooey-Recalls-Childrens-Sweatshirts-with-Drawstrings-Due-to-Strangulation-Hazard)
- **Seat connections.** Within furniture recalls marked FALLING, the recall reason mentioned **break** in **64/130** notices with **seat** in the appearance text, versus **32/137** without it. In one official notice, the wooden dowels in a fabric seat could break or slip out. Test the connection between the seat and frame for both failure modes. [CPSC 05-561](https://www.cpsc.gov/Recalls/2005/cpsc-ll-bean-inc-announce-recall-of-directors-chairs-replacement-seats)

## 7. Conclusion, limitations, and next steps

**Our contribution was a two-step design check grounded in past recalls.** A designer first gets a short list of hazards to investigate. For patterns with clear evidence in the recall text, we can then show which part to inspect, how it may fail, and which official notice describes the failure. The hoodie and seat examples show how the same approach can lead to different, concrete checks.

Some generated captions and labels can disagree with CPSC wording. We would check more of them against the official text, review shock-related notices in the broad OTHER label, and link repeat notices by model and date. Sales and usage data would help estimate how often failures happen in all products on the market. An independent recall archive would let us test how well the shortlist transfers to a new source.

## Team contributions and reproducibility

| Team member | Contribution |
|---|---|
| Xie Kexin (2430026231) | Motivation, dataset preparation, and notice reconciliation (34%) |
| Wei Yihan (2430026215) | Apriori, K-means, and baseline pattern analysis (33%) |
| Xuan Yiguo (2430026247) | Classification, ensemble experiments, and design-case analysis (33%) |

The [source code package](Group11_Source_Code.zip) includes the shared data snapshot, the cleaning and analysis code, and one notebook with saved results and run instructions.

## Appendix. Ensemble follow-up after the presentation

We used held-out base predictions to train stacking models. The two-model stack used logistic regression and XGBoost, the three-model stack added kNN, and LambdaMART used model scores, ranks, and product context to order the eleven hazards. We also checked 1,528 notices from 2019–2024 using models trained on earlier notices, with shared product groups removed from training. [XGBoost learning-to-rank documentation](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)

The tuned XGBoost weight ranged from **10% to 30%** across five folds and was **40%** on the earlier training data. LambdaMART scored **81.60%** in five-fold testing and **79.38%** on later notices, compared with **81.65%** and **79.58%** for the original vote. Giving each hazard equal weight through Macro-F1, the three-model stack raised the five-fold score from **0.4464 to 0.4563**, while Hit@2 fell to **80.96%**. A more flexible ensemble helped recover some hazards, especially IMPACT and OTHER, and the original vote remained a strong choice for overall Hit@2.
