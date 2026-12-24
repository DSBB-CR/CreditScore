import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier



model_lg_regres = LogisticRegression(
    max_iter=10000, 
    class_weight='balanced'
)

model_rand_tree = RandomForestClassifier(
    class_weight='balanced',
    n_estimators=100,
    criterion='gini',
    max_depth=None,
    max_features='sqrt',
    random_state=42
)