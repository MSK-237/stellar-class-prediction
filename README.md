# Predicting Stellar Class Using Machine Learning

This project predicts whether a celestial object belongs to the GALAXY, STAR, or QSO class using astronomical observation data. The solution was developed for the Kaggle Playground Series S6E6 competition and uses machine learning techniques to classify stellar objects based on photometric measurements, redshift values, spectral characteristics, and sky coordinates.

## Project Links

- [Kaggle Notebook](https://www.kaggle.com/code/mhskaya/predicting-stellar-class-using-machine-learning)
- [Live Demo](https://huggingface.co/spaces/MSK34/stellar-class-prediction)

## Project Overview

The dataset contains astronomical observations collected from different wavelength bands along with positional and spectral information. The objective is to classify celestial objects into one of three categories:

- GALAXY
- STAR
- QSO (Quasi-Stellar Object)

The project includes data exploration, feature engineering, model development, evaluation, and deployment.

## Feature Engineering

Several astronomy-inspired features were created to improve model performance:

### Color Index Features

```python
u_g = u - g
g_r = g - r
r_i = r - i
i_z = i - z
```

These features represent differences between wavelength bands and are commonly used in astronomical classification tasks.

### Brightness Features

```python
total_brightness
mean_brightness
```

These variables summarize the overall luminosity of observed objects.

## Competition Metric

The competition uses **Balanced Accuracy** as the official evaluation metric. This metric is appropriate because the target classes are not evenly distributed across the dataset.

## Models Used

### Baseline Model

- Random Forest Classifier

### Improved Model

- CatBoost Classifier
  - iterations = 1000
  - depth = 10
  - learning_rate = 0.03

## Final Results

| Model | Balanced Accuracy |
|---------|---------:|
| Random Forest | ~0.945 |
| CatBoost (Initial) | 0.9467 |
| CatBoost (Improved) | 0.9485 |

### Kaggle Public Leaderboard Score

**0.95188**

The improved CatBoost model achieved the best competition score and outperformed the baseline Random Forest model.

## Feature Importance Highlights

The most influential variables were:

1. redshift
2. g_r
3. z
4. r_i
5. spectral_type
6. galaxy_population

Redshift was by far the most important feature for distinguishing between different stellar object classes.

## Streamlit Application

The Streamlit application allows users to enter astronomical observation values and instantly predict whether the object is a GALAXY, STAR, or QSO. The application automatically generates the same engineered features used during model training.

## Project Structure

```text
stellar-class-prediction
├── src
│   ├── app.py
│   ├── stellar_class_model.pkl
│   ├── target_encoder.pkl
│   └── feature_columns.pkl
│
├── predicting_stellar_class_using_machine_learning.ipynb
├── requirements.txt
└── README.md
```


```

## Requirements

```text
streamlit
pandas
scikit-learn
catboost
```

## Key Findings

- Redshift is the strongest predictor of stellar class.
- Astronomy-based color index features significantly improved model performance.
- CatBoost outperformed Random Forest on both validation and leaderboard evaluations.
- Coordinate interaction features such as alpha_delta and alpha_delta_ratio did not improve performance.

## Conclusion

This project demonstrates how machine learning can effectively classify celestial objects using astronomical observation data. Through feature engineering and model optimization, the final CatBoost model achieved a public leaderboard score of **0.95188**, providing strong classification performance across all target classes.
