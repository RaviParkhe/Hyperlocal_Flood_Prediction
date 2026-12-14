from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, RANDOM_STATE

def make_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])

def model_definitions():
    return {
      "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
      "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, weights="distance"),
      "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced", max_depth=12, min_samples_leaf=2)
    }

def make_model(estimator):
    return Pipeline([("preprocessor", make_preprocessor()), ("classifier", MultiOutputClassifier(estimator))])
