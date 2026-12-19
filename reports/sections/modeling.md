# 5 · Feature engineering and modeling
**Muhammad Abubakar · CMS 526131 · Group 16 · CS-404**

## Sensor representation
The experiment used all 10,299 UCI HAR windows. Each window contains 128 samples at 50 Hz (2.56 seconds), with a 64-sample overlap. The loader preserves the dataset's original window boundaries. The segmentation function also accepts individual continuous recordings. Combining recordings before segmentation would risk mixing participants or activity labels.

Total acceleration retains orientation information, body acceleration describes movement and gyroscope readings describe rotation. Each of the nine axes contributes mean, standard deviation, minimum, maximum, median absolute deviation, sum of squares, dominant nonzero FFT frequency, positive-frequency spectral energy and spectral entropy. The spectral energy is the sum of squared positive-frequency FFT magnitudes divided by window length. Each sensor also contributes mean signal magnitude area and three axis correlations. This gives 93 predictors. Subject IDs are used only for splitting.

## Experiment design
Sara's loader and cleaning functions aligned the labels and participant IDs with the raw signals. No missing or duplicate UCI feature rows were found. Her grouped split function produced 7,206 training windows from 21 people, 1,587 validation windows from five people and 1,506 test windows from four people (19, 20, 25 and 30). No participant appeared in two sets. These partitions differ from the original UCI split and the earlier team notebook.

For each family, GridSearchCV compared two settings with three-fold GroupKFold on training subjects. Standard scaling was fitted inside each fold for SVM, Logistic Regression and KNN. Random Forest used 200 trees. The validation macro F1 determined the selected family before test evaluation. All reported test scores use the same subjects. The random seed was 42. The notebook requests scikit-learn 1.8.0. The values below come from the exported results.json.

| Model | Selected setting | CV macro F1 | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|---:|
| Random Forest | max_depth = 16 | 0.9111 | 0.8996 | 87.78% | 0.8701 |
| SVM | C = 10 | 0.9038 | 0.9009 | 91.30% | 0.9062 |
| Logistic Regression | C = 1 | 0.8989 | 0.8517 | 91.04% | 0.9026 |
| KNN | n_neighbors = 11 | 0.8624 | 0.8641 | 82.40% | 0.8131 |

## Findings
The RBF SVM correctly classified 1,375 of 1,506 test windows. Logistic Regression made four more errors. With only four test participants, this difference offers limited evidence of a consistent advantage. The most frequent SVM mistake was classifying 33 of 204 downstairs windows as upstairs. A future experiment could measure whether adding vertical displacement information improves stair direction recognition.

The largest impurity-based importance in the tuned Random Forest came from maximum total acceleration on the X axis (7.05%). This is a property of the forest and does not explain individual SVM decisions.

![Model comparison](../figures/model_comparison.png)

![SVM counts by true and predicted activity](../figures/model_matrix.png)

Source dataset · Anguita et al., Human Activity Recognition Using Smartphones, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
