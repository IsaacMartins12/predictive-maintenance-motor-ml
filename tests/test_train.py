import joblib
import mlflow
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import train as train_module


class TestBuildModel:
    @pytest.mark.parametrize(
        "name,params,expected_cls",
        [
            ("logistic_regression", {"enabled": True, "max_iter": 200}, LogisticRegression),
            ("decision_tree", {"enabled": True, "random_state": 42}, DecisionTreeClassifier),
            ("random_forest", {"enabled": True, "n_estimators": 10, "random_state": 42}, RandomForestClassifier),
            ("xgboost", {"enabled": True, "n_estimators": 10, "max_depth": 3}, XGBClassifier),
        ],
    )
    def test_build_model_instantiates_expected_classifier(self, name, params, expected_cls):
        model = train_module.build_model(name, params)

        assert isinstance(model, expected_cls)

    def test_build_model_raises_for_unknown_name(self):
        with pytest.raises(ValueError, match="Modelo desconhecido"):
            train_module.build_model("neural_magic", {"enabled": True})


class TestTrainAndLog:
    @pytest.fixture
    def motor_split(self):
        df = pd.read_csv(train_module.DATA_PATH).sample(n=400, random_state=42)
        X = df.drop("Label", axis=1)
        y = df["Label"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        return X_train, X_test, y_train, y_test, X.columns

    def test_train_and_log_sklearn_model_persists_artifact(self, motor_split, tmp_path, monkeypatch):
        X_train, X_test, y_train, y_test, features = motor_split
        mlflow_dir = tmp_path / "mlruns"
        models_dir = tmp_path / "models"
        mlflow.set_tracking_uri(mlflow_dir.as_uri())
        mlflow.set_experiment("test-motor-sklearn")
        monkeypatch.setattr(train_module, "MODEL_DIR", models_dir)

        result = train_module.train_and_log(
            "decision_tree",
            {"enabled": True, "random_state": 42},
            X_train,
            X_test,
            y_train,
            y_test,
            features,
        )

        assert result["model_name"] == "decision_tree"
        assert 0.8 <= result["f1_weighted"] <= 1.0
        saved_path = models_dir / "decision_tree.pkl"
        assert saved_path.exists()

        loaded = joblib.load(saved_path)
        preds = loaded.predict(X_test.head(5))
        assert len(preds) == 5

    def test_train_and_log_xgboost_decodes_labels(self, motor_split, tmp_path, monkeypatch):
        X_train, X_test, y_train, y_test, features = motor_split
        mlflow_dir = tmp_path / "mlruns"
        models_dir = tmp_path / "models"
        mlflow.set_tracking_uri(mlflow_dir.as_uri())
        mlflow.set_experiment("test-motor-xgboost")
        monkeypatch.setattr(train_module, "MODEL_DIR", models_dir)

        result = train_module.train_and_log(
            "xgboost",
            {"enabled": True, "n_estimators": 10, "max_depth": 3, "random_state": 42},
            X_train,
            X_test,
            y_train,
            y_test,
            features,
        )

        assert result["model_name"] == "xgboost"
        assert 0.8 <= result["accuracy"] <= 1.0
        assert (models_dir / "xgboost.pkl").exists()
