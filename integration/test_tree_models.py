"""The numpy models of integration/tree_models.py reproduce scikit-learn's predictions (.venv-train).

    .venv-train/Scripts/python.exe -m unittest integration.test_tree_models
"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from integration.pit_network import FEATURES, PitNetwork, load_model
from integration.tree_models import TreeModel

try:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor
    from integration.tree_models import export_forest, export_hist_gradient_boosting, export_logistic
except ImportError:          # the simulator environment has no scikit-learn
    DecisionTreeRegressor = None


def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURES)))
    x[:, 5] = rng.integers(0, 2, n)                  # a 0/1 feature, as the one-hot inputs
    y = np.column_stack([x[:, 0] - 0.5 * x[:, 1] ** 2 + 0.1 * rng.normal(size=n),
                         3 * np.sin(x[:, 2]) + x[:, 5] + 0.1 * rng.normal(size=n)])
    return x, y


@unittest.skipIf(DecisionTreeRegressor is None, "needs scikit-learn")
class TreeModelTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.x, self.y = data()
        self.test_x, _ = data(500, seed=1)

    def tearDown(self):
        self.folder.cleanup()

    def path(self, name):
        return Path(self.folder.name) / name

    def test_decision_tree_and_forest(self):
        for name, model in [("tree.npz", DecisionTreeRegressor(max_depth=8, random_state=0)),
                            ("forest.npz", RandomForestRegressor(n_estimators=5, max_depth=6, random_state=0))]:
            model.fit(self.x, self.y)
            export_forest(model, FEATURES, self.path(name))
            loaded = load_model(self.path(name))
            self.assertIsInstance(loaded, TreeModel)
            np.testing.assert_allclose(loaded.predict(self.test_x), model.predict(self.test_x), rtol=1e-6, atol=1e-9)

    def test_one_model_per_output(self):
        models = [RandomForestRegressor(n_estimators=4, max_depth=5, random_state=k).fit(self.x, self.y[:, k])
                  for k in (0, 1)]
        export_forest(models, FEATURES, self.path("two.npz"))
        expected = np.column_stack([m.predict(self.test_x) for m in models])
        np.testing.assert_allclose(load_model(self.path("two.npz")).predict(self.test_x), expected, rtol=1e-6, atol=1e-9)

    def test_hist_gradient_boosting(self):
        models = [HistGradientBoostingRegressor(max_iter=30, random_state=0).fit(self.x, self.y[:, k]) for k in (0, 1)]
        export_hist_gradient_boosting(models, FEATURES, self.path("gb.npz"))
        loaded = load_model(self.path("gb.npz"))
        expected = np.column_stack([m.predict(self.test_x) for m in models])
        np.testing.assert_allclose(loaded.predict(self.test_x), expected, rtol=1e-6, atol=1e-9)

    def test_logistic_pits_when_probability_at_least_half(self):
        label = self.y[:, 0] < 0
        scaler = StandardScaler().fit(self.x)
        classifier = LogisticRegression(max_iter=500).fit(scaler.transform(self.x), label)
        export_logistic(scaler, classifier, FEATURES, self.path("logit.npz"))
        prediction = load_model(self.path("logit.npz")).predict(self.test_x)
        p = classifier.predict_proba(scaler.transform(self.test_x))[:, 1]
        np.testing.assert_allclose(prediction[:, 0], 0.5 - p, atol=1e-9)

    def test_one_row_as_in_the_simulator(self):
        model = DecisionTreeRegressor(max_depth=4, random_state=0).fit(self.x, self.y)
        export_forest(model, FEATURES, self.path("tree.npz"))
        row = list(self.test_x[0])
        self.assertEqual(load_model(self.path("tree.npz")).predict(row).shape, (1, 2))

    def test_few_rows_path_matches_vectorised(self):
        forest = RandomForestRegressor(n_estimators=5, max_depth=6, random_state=0).fit(self.x, self.y)
        export_forest(forest, FEATURES, self.path("forest.npz"))
        models = [HistGradientBoostingRegressor(max_iter=20, random_state=0).fit(self.x, self.y[:, k]) for k in (0, 1)]
        export_hist_gradient_boosting(models, FEATURES, self.path("gb.npz"))
        for name in ("forest.npz", "gb.npz"):
            model = load_model(self.path(name))
            few = np.vstack([model.predict(self.test_x[i:i + 3]) for i in range(0, 30, 3)])
            np.testing.assert_allclose(few, model.predict(self.test_x[:30]), rtol=1e-9, atol=1e-12)


class LoadModelTest(unittest.TestCase):
    def test_mlp_file_still_loads_as_network(self):
        path = Path(__file__).resolve().parent / "models" / "pit_network_v1.npz"
        if not path.is_file():
            self.skipTest("no stored network")
        self.assertIsInstance(load_model(path), PitNetwork)


if __name__ == "__main__":
    unittest.main()
