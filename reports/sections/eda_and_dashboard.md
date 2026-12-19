## EDA, evaluation and dashboard (Quratulain Afzal)

### Descriptive insights
- The dataset has 10299 windows from 30 subjects and 561 features.
- Biggest class: LAYING (18.9%); smallest: WALKING_DOWNSTAIRS (13.7%), so classes are fairly balanced.
- Dynamic activities (walking, stairs) show much larger signal variation than static ones (see eda_distributions.png and eda_pca.png).

### Predictive insights
- Logistic Regression reaches 95.9% accuracy and 0.960 macro F1 on test subjects it never saw.
- Weakest activity: STANDING (F1 0.93).

### Prescriptive recommendations
- Most frequent mistake: STANDING predicted as SITTING (30 windows). Add features or a second sensor position for this pair.
- Use a confidence threshold before raising alerts in healthcare use.
- Collect data from more varied people (for example elderly users) and retrain periodically.
