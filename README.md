# Climate Health Mortality (Uganda)

**Can the details of a death record (age, sex, place and weather) tell us whether the death was climate sensitive?**

This project builds and compares machine-learning models that predict whether a recorded death in Uganda was climate-sensitive, and uses them to find out which factors matter most. 
The main finding: **age drives almost all of the predictive power. Weather and location add nothing measurable.**

---

## 1. The problem

Health agencies have limited budgets. If they know which groups, areas and seasons suffer most from climate sensitive causes of death, they can prepare earlier (clinics, clean water, early warnings) and spend where it counts.

**Task:** binary classification. The target `is_climate_sensitive` is `1` if the death was climate-sensitive and `0` if not.

**Why accuracy alone misleads:** about 65% of deaths in the data are climate-sensitive. A "model" that guesses *climate-sensitive* every time is right 65% of the time and scores F1 0.79, so results are always compared against that baseline, and judged on ROC-AUC, PR-AUC and balanced accuracy as well as F1.

## 2. The data

| Item | Detail |
|---|---|
| Labelled records (train) | about 3,150 deaths | 3146 rows and 13 columns |
| Unlabelled records (test) | 1030 rows and 12 columns |
| Class balance | about 65% climate-sensitive, 35% not |
| Features | age, gender, zone, location, latitude, longitude, minimum / maximum / average temperature, precipitation |

Data notes:
- About 35% of records have `age = 0`. This is probably infants under one year.
- Test-set latitudes include locations outside the range seen in training, so performance on new districts may be lower than the hold-out results below.

## 3. Approach

1. **Data validation** - schema, ranges, missing values, duplicates, train vs test consistency.
2. **Cleaning and exploratory analysis** - distributions, seasonality, age and geography patterns, with interpretation under each chart.
3. **Feature engineering, encoding and scaling** - one-hot encoding for categories; three scalers compared (StandardScaler, MinMaxScaler, RobustScaler).
4. **Five models compared** on the same cross-validation folds:
   - Logistic Regression (simple, interpretable baseline)
   - Decision Tree
   - Random Forest (Breiman, 2001)
   - Gradient Boosting (Friedman, 2001)
   - HistGradientBoosting (fast gradient boosting for tabular data)
5. **Hyperparameter tuning** with `RandomizedSearchCV` and stratified cross-validation.
6. **Class-imbalance handling** - seven options compared (no handling, class weights, random over-sampling, SMOTE, ADASYN, SMOTETomek, random under-sampling).
7. **Threshold selection** from out-of-fold predictions on the training data only (never on the test set).
8. **Evaluation** - confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, balanced accuracy, ROC and precision-recall curves, permutation importance.
9. **Interpretation for the business**, limitations and next steps.

## 4. Key findings

### Age is the main driver

The share of deaths that were climate-sensitive falls steadily with age (overall rate: 65%):

| Age group | Climate-sensitive share |
|---|---|
| 0 (infants) | 79% |
| 1 to 5 | **92%** |
| 6 to 15 | 62% |
| 16 to 45 | 51% |
| 46 to 65 | 43% |
| 65 and over | 29% |

### Weather and location add nothing measurable

Five-fold cross-validated ROC-AUC using different feature groups (0.50 = guessing):

| Features used | ROC-AUC |
|---|---|
| Age only | 0.764 |
| Weather only | 0.511 |
| Location only | 0.489 |
| Age + gender | 0.767 |
| All features | 0.763 |

Permutation importance agrees: shuffling `age` lowers ROC-AUC by about 0.29, while every other feature changes it by less than 0.01.

### Model comparison (hold-out set, default settings)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Baseline: always predict "climate-sensitive" | 0.50 | 0.65 | 0.79 |
| Logistic Regression | 0.744 | 0.813 | 0.815 |
| Decision Tree | 0.737 | 0.792 | 0.773 |
| Random Forest | 0.761 | 0.845 | 0.800 |
| Gradient Boosting | **0.779** | **0.856** | 0.815 |
| HistGradientBoosting | 0.732 | 0.829 | 0.781 |
| Gradient Boosting (tuned, final) | 0.779 | 0.856 | 0.810 |

What this tells us:
- All five models land in a narrow band, and the simple Logistic Regression matches the complex ones. The reason is that there is really only one useful clue (age), so more complex models have nothing extra to learn.
- Two models score below the F1 of the "always guess yes" baseline, so F1 alone overstates performance. Ranking quality (ROC-AUC, PR-AUC) and balanced accuracy are the fairer yardsticks.
- Tuning improved scores only slightly, within the variation between folds. The limit is the information in the data, not the model settings.

### Imbalance handling

With a 65/35 split, special treatment is not needed. Ranking quality (PR-AUC) barely changes between methods, doing nothing gives the best F1, and random under-sampling is clearly worst because it throws away scarce data.

### Final model performance

Final Model: Gradient Boosting (tuned), decision threshold 0.574, chosen with Youden's J on out-of-fold training predictions, so the hold-out set did not influence it. 
On 630 unseen deaths it reached ROC-AUC [0.779], PR-AUC [0.856] (guessing: 0.65), accuracy 75.7% (guessing: 65.1%) and balanced accuracy 0.740 (guessing: 0.50).
It caught 327 of 410 climate-sensitive deaths (recall 79.8%), and about 82 of every 100 deaths it flagged were truly climate-sensitive. 
It also correctly cleared 150 of 220 non-climate deaths (68.2%).

On 630 deaths the model had never seen, it classified 75.7% correctly, against 65.1% for always guessing "climate-sensitive". Balanced accuracy was 0.740 (guessing gives 0.50), and macro F1 was 0.736 (guessing gives about 0.39).

## 5. Executive summary 

**The question.** Can the details of a death record (age, sex, place and the weather) tell us whether the death was climate sensitive?

**What we did.** We studied about 3,150 recorded deaths in Uganda, about 2 in 3 of which were climate-sensitive. We tested five prediction methods and checked them on deaths they had never seen.

**What we found.**
- **Age is the main clue.** Of every 100 deaths among children aged 1 to 5, about 92 were climate-sensitive. For infants it was about 79, and for people over 65 only about 29.
- **Weather and location did not help.** Using weather alone, or location alone, predicted no better than guessing. Adding them to age made no improvement.
- **Simple methods worked as well as complex ones**, because there is really only one useful clue.
- Using age, the models rank the right death higher about 3 times in 4, which is useful but not precise.

**What we recommend.**
1. Focus climate-health preparedness on young children, especially ages 1 to 5, then infants.
2. Do not build weather-based warning tools from this data alone. It does not show a link, so collect better local weather and exposure data first.
3. A simple age-based screening rule is nearly as good as the machine-learning models, and cheaper and easier to explain.
4. Improve the records: confirm what age 0 means for the 35% of records that have it, and clarify how "climate-sensitive" is defined.
5. Pilot with health officers before wider use, and test in new districts.

**Limits.** The results show association, not cause. Accuracy is moderate, and results may differ in districts outside the training data.

## 6. Limitations and next steps

**Limitations**
- Associations only; this analysis cannot show that weather or age *causes* climate-sensitive deaths.
- Moderate predictive power (ROC-AUC about 0.75 to 0.78), almost entirely from age.
- Weather values may be too coarse (district or date level) to reflect individual exposure.
- Hold-out results come from a random split. Test-set locations extend beyond the training range, so performance on new districts may be lower. A grouped-by-district check is recommended.
- The definition of "climate-sensitive" and the meaning of `age = 0` need confirming.

**Next steps**
- Obtain finer local weather, flooding and disease-surveillance data and re-test whether weather adds value.
- Validate with a group split by district.
- Add cause-of-death detail so the climate link can be examined directly.
- Pilot the age-based screening with health officers.

## 7. Repository contents

| File | Description |
|---|---|
| `README.md` | This file |
| `[01_problem_statement.ipynb]` | Business problem statement |
| `[02_Data_preprocessing.ipynb]` | [Data cleaning and validation |
| `[03_EDA.ipynb]` | Exploratory Data Analysis |
| `[04_feature_engineering.ipynb]` | Feature engineering |
| `05_modelling.ipynb` | Encoding, model comparison, tuning, imbalance handling and evaluation |
| `06_executive_summary.ipynb` | Executive Summary |
HTML exports of the notebooks |

