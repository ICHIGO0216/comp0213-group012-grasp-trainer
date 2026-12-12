"""Predict grasp success from the gripper's relative pose."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .errors import ValidationError

CLASSIFIERS = {
    "Random forest": lambda: RandomForestClassifier(
        n_estimators=200, random_state=0),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC()),
    "k-nearest neighbours": lambda: make_pipeline(
        StandardScaler(), KNeighborsClassifier(5)),
}


class GraspClassifier:
    """A grasp classifier and its cross-validation results."""

    MIN_SAMPLES = 120  # At least 60 grasps per outcome

    def __init__(self, kind):
        """Set up the selected classifier before training."""
        if kind not in CLASSIFIERS:
            raise ValidationError(f"Unknown classifier: {kind}")
        self.kind = kind
        self._model = CLASSIFIERS[kind]()
        self.samples = self.accuracy = self.confusion = None

    def train(self, data):
        """Balance the outcomes and run five-fold cross-validation.

        The last column holds the labels. Each grasp gets a prediction
        from a model trained on the other four folds. After scoring the
        predictions, fit the classifier again on all retained grasps.
        """
        label = data.columns[-1]
        per_class = data[label].value_counts().reindex([0, 1], fill_value=0)
        if 2 * per_class.min() < self.MIN_SAMPLES:
            raise ValidationError(
                f"Training needs at least {self.MIN_SAMPLES // 2} successful "
                f"and {self.MIN_SAMPLES // 2} failed grasps. The chosen run "
                f"has {per_class[1]} successful and {per_class[0]} failed: "
                "generate a larger one.")
        data = data.groupby(label).sample(per_class.min(), random_state=0)
        features, labels = data.iloc[:, :-1].values, data[label].values

        predicted = cross_val_predict(self._model, features, labels, cv=5)
        self.samples = len(data)
        self.accuracy = float(accuracy_score(labels, predicted))

        # Rows show actual outcomes, columns show predictions.
        self.confusion = confusion_matrix(labels, predicted).tolist()
        self._model.fit(features, labels)

    def predict(self, features):
        """Return True if the classifier expects the grasp to hold."""
        return bool(self._model.predict([features])[0])
