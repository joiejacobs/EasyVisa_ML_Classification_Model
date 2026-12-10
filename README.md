# EasyVisa: Predicting Visa Approval with Ensemble Models

## Business Problem
The Office of Foreign Labor Certification (OFLC) reviews employer applications to hire foreign workers. In FY 2016 it processed 775,979 employer applications for 1,699,957 positions, and the number grows every year, so reviewing each case by hand is getting slower.

## Objective
Build a classification model that predicts whether a visa application will be certified or denied, and identify the factors that most influence the outcome, so OFLC can shortlist cases.

## What I Did
- Explored 25,480 applications across 12 columns, with no missing values and no duplicates.
- Corrected impossible values: some employers reported a negative number of employees, so I set the minimum to 1.
- Engineered features by grouping high-cardinality columns into three bins each: employer size (7,101 unique employee counts became Small, Medium and Large), year established (199 unique years became Legacy, Established and Startup) and prevailing wage (three wage bands).
- Split the data 60/20/20 into training, validation and test sets, stratified on case status, and one-hot encoded the categorical features.
- Compared 5 models (Bagging, Random Forest, Gradient Boosting, AdaBoost, Decision Tree) on the original data, on oversampled data (SMOTE) and on undersampled data.
- Tuned 3 candidates with RandomizedSearchCV (5-fold cross-validation, scored on recall). The final model is Gradient Boosting trained on the oversampled data, using the settings the search selected.
- Chose recall as the main metric: a false negative screens out a qualified applicant. Because certified cases are the majority (66.79%), I also checked precision and F1, so the model can't score well by approving everyone.

## Key Insights
- 66.79% of applications were certified.
- Education had the strongest link to approval: Doctorate 87.23%, Master's 78.63%, Bachelor's 62.21%, High School 34.04%.

![Approval rate by education](images/approval_by_education.png)

- Applicants with job experience were certified 74.48% of the time, compared with 56.13% without.
- **Final model on the test set:** Recall 0.759, Precision 0.809, F1 0.783, Accuracy 0.719.
- The most important features were job experience, High School education, Master's degree, yearly wage unit, continent (Europe), Doctorate and required job training.

![Feature importance](images/feature_importance.png)

## Recommendations
Shortlist applicants who:
- have job experience (certified 74.48% vs 56.13% without)
- have a Master's degree (78.63%)
- are applying for a position paid as a yearly salary (69.89% vs 34.63% for hourly)

High School education and job training were left out of this profile even though they rank high in feature importance, because importance shows how much the model relies on a feature, not which direction it pushes. High School applicants (ranked 2nd) were certified only 34.04% of the time, and positions requiring training (ranked 7th) were certified at nearly the same rate as those that didn't (67.88% vs 66.65%).

## Ethical Consideration: Continent of Origin
* In the final model, continent_Europe is the 5th most important feature (about 0.07). In the data, European applicants were certified 79.23% of the time, the highest of any continent. South American applicants had the lowest rate, 57.86%.
* A shortlisting tool that ranks European applicants higher would turn this historical pattern into policy. It would favor applicants by where they come from rather than by their qualifications.
* The gap may reflect factors linked to continent, such as education, job type or wage level, rather than continent itself. The model can't tell these apart.

For this reason, I left continent out of the recommended applicant profile. A tool like this should be audited for disparate outcomes by region before use, or retrained without continent, with a comparison of how much performance changes.

## How to Run
1. Download this repository (Code > Download ZIP).
2. Install the libraries: `pip install -r requirements.txt`
3. Open `EasyVisa_ML_Classification_Model.ipynb` in Jupyter, VS Code or Google Colab, with `EasyVisa.csv` in the same folder.
4. Run all cells.

## Skills & Tools
Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE, random undersampling), Matplotlib, seaborn · EDA, outlier treatment, feature engineering, ensemble methods (bagging and boosting), hyperparameter tuning, model evaluation
