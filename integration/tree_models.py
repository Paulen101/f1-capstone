"""Decision-tree, random-forest, gradient-boosting and logistic pit-timing models in plain numpy.

Trained in .venv-train with scikit-learn (notebooks/4_9_model_comparison.ipynb) and saved as .npz, so the
simulator's Python 3.8 environment races them without scikit-learn, like the MLP of integration/pit_network.py.
TreeModel has PitNetwork's interface: `features` and `predict(x)` -> one row (AdvantagePosition,
AdvantageTime_s) per input row, so NetworkVSE and pit_now() use it unchanged. integration.pit_network.load_model
picks the class from the file.

Kinds (the "kind" entry of the .npz):
    trees     regression trees: prediction = base + sum over trees of weight * leaf value (two columns). A
              decision tree is one tree (weight 1), a random forest the mean of its trees (weight 1/n), and a
              gradient-boosted model one sequence of trees per output (weight 1, base = its baseline).
    logistic  a classifier of "pitting now is better" (the label rule pit_now() on the targets): probability
              p, returned as (0.5 - p, 0.5 - p), so pit_now() pits exactly when p >= 0.5 and the compound with
              the highest p is preferred.

The export functions take fitted scikit-learn models; scikit-learn is only needed by the caller.
"""
import numpy as np

KINDS = ("trees", "logistic")


class TreeModel:
    """A saved tree ensemble or logistic model; outputs in pit_network.TARGETS units."""

    def __init__(self, path):
        data = np.load(str(path), allow_pickle=False)
        self.kind = str(data["kind"])
        if self.kind not in KINDS:
            raise ValueError("%s: unknown model kind %s" % (path, self.kind))
        self.features = [str(x) for x in data["features"]]
        from integration.pit_network import FEATURES
        if any(name not in FEATURES for name in self.features):
            raise ValueError("Model was trained on unknown features: retrain it")
        self.columns = [FEATURES.index(name) for name in self.features]
        self.n_full = len(FEATURES)
        if self.kind == "trees":
            self.left, self.right = data["left"], data["right"]
            self.feature, self.threshold = data["feature"], data["threshold"]
            self.value, self.roots, self.weights = data["value"], data["roots"], data["weights"]
            self.base = data["base"]
            self.float32 = data["float32"].astype(bool)      # per tree: scikit-learn trees compare float32 inputs
        else:
            self.mean, self.scale = data["mean"], data["scale"]
            self.coef, self.intercept = data["coef"], float(data["intercept"])

    def _columns(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] == self.n_full and len(self.features) != self.n_full:
            x = x[:, self.columns]
        return x

    def _leaves(self, x, root, as_float32):
        xs = x.astype(np.float32).astype(np.float64) if as_float32 else x
        node = np.full(len(xs), root, dtype=np.int64)
        rows = np.arange(len(xs))
        inner = self.left[node] >= 0
        while inner.any():
            r, n = rows[inner], node[inner]
            go_left = xs[r, self.feature[n]] <= self.threshold[n]
            node[r] = np.where(go_left, self.left[n], self.right[n])
            inner = self.left[node] >= 0
        return node

    def _predict_few(self, x) -> np.ndarray:
        """The same as the vectorised path for a handful of rows (one decision in the simulator), in plain
        Python, which is much faster there than numpy calls per tree level."""
        if not hasattr(self, "_lists"):
            self._lists = (self.left.tolist(), self.right.tolist(), self.feature.tolist(), self.threshold.tolist())
        left, right, feature, threshold = self._lists
        out = np.tile(self.base, (len(x), 1)).astype(np.float64)
        for i, row in enumerate(x):
            row64 = row.tolist()
            row32 = row.astype(np.float32).astype(np.float64).tolist()
            for root, weight, as_float32 in zip(self.roots.tolist(), self.weights.tolist(), self.float32.tolist()):
                values, node = (row32 if as_float32 else row64), root
                while left[node] >= 0:
                    node = left[node] if values[feature[node]] <= threshold[node] else right[node]
                out[i] += weight * self.value[node]
        return out

    def predict(self, x) -> np.ndarray:
        x = self._columns(x)
        if self.kind == "trees" and len(x) <= 8:
            return self._predict_few(x)
        if self.kind == "logistic":
            z = ((x - self.mean) / self.scale) @ self.coef + self.intercept
            p = 1.0 / (1.0 + np.exp(-z))
            return np.column_stack([0.5 - p, 0.5 - p])
        out = np.tile(self.base, (len(x), 1)).astype(np.float64)
        for root, weight, as_float32 in zip(self.roots, self.weights, self.float32):
            out += weight * self.value[self._leaves(x, int(root), bool(as_float32))]
        return out


def _write_trees(path, features, trees, base):
    """trees: list of (left, right, feature, threshold, value (n_nodes, 2), weight, float32) with node indices
    local to the tree and -1 for a leaf."""
    parts = {k: [] for k in ("left", "right", "feature", "threshold", "value")}
    roots, weights, float32 = [], [], []
    offset = 0
    for left, right, feature, threshold, value, weight, f32 in trees:
        leaf = np.asarray(left) < 0
        parts["left"].append(np.where(leaf, -1, np.asarray(left) + offset))
        parts["right"].append(np.where(leaf, -1, np.asarray(right) + offset))
        parts["feature"].append(np.where(leaf, 0, np.asarray(feature)))
        parts["threshold"].append(np.asarray(threshold, dtype=np.float64))
        parts["value"].append(np.asarray(value, dtype=np.float64))
        roots.append(offset)
        weights.append(weight)
        float32.append(f32)
        offset += len(left)
    np.savez(str(path), kind="trees", features=np.array(features),
             left=np.concatenate(parts["left"]).astype(np.int64), right=np.concatenate(parts["right"]).astype(np.int64),
             feature=np.concatenate(parts["feature"]).astype(np.int64), threshold=np.concatenate(parts["threshold"]),
             value=np.concatenate(parts["value"]), roots=np.array(roots, dtype=np.int64),
             weights=np.array(weights, dtype=np.float64), base=np.asarray(base, dtype=np.float64),
             float32=np.array(float32, dtype=bool))


def _sklearn_tree(tree, weight, single=None):
    """single: the output column of a one-output tree; None for a tree with both outputs."""
    t = tree.tree_
    if single is None:
        value = t.value[:, :, 0]
        if value.shape[1] != 2:
            raise ValueError("expected a tree with two outputs (position, time)")
    else:
        value = np.zeros((t.node_count, 2))
        value[:, single] = t.value[:, 0, 0]
    return (t.children_left, t.children_right, t.feature, t.threshold, value, weight, True)


def export_forest(model, features, path):
    """A fitted DecisionTreeRegressor or RandomForestRegressor with two outputs, or a list of two such models
    with one output each (position, time), e.g. when each target is fitted on the rows where it exists."""
    trees = []
    for column, part in enumerate(model if isinstance(model, (list, tuple)) else [model]):
        members = getattr(part, "estimators_", [part])
        for member in members:
            left, right, feature, threshold, value, weight, f32 = _sklearn_tree(
                member, 1.0 / len(members), single=column if isinstance(model, (list, tuple)) else None)
            trees.append((left, right, feature, threshold, value, weight, f32))
    _write_trees(path, features, trees, np.zeros(2))


def export_hist_gradient_boosting(models, features, path):
    """Two fitted HistGradientBoostingRegressor, one per output (position, time); inputs without missing values."""
    trees, base = [], np.zeros(2)
    for column, model in enumerate(models):
        base[column] = float(np.ravel(model._baseline_prediction)[0])
        for (predictor,) in model._predictors:
            nodes = predictor.nodes
            leaf = nodes["is_leaf"].astype(bool)
            value = np.zeros((len(nodes), 2))
            value[:, column] = np.where(leaf, nodes["value"], 0.0)
            left, right = nodes["left"].astype(np.int64), nodes["right"].astype(np.int64)   # stored unsigned
            trees.append((np.where(leaf, -1, left), np.where(leaf, -1, right),
                          nodes["feature_idx"], nodes["num_threshold"], value, 1.0, False))
    _write_trees(path, features, trees, base)


def export_logistic(scaler, classifier, features, path):
    """A fitted StandardScaler and binary LogisticRegression (class 1 = pitting now is better)."""
    np.savez(str(path), kind="logistic", features=np.array(features), mean=scaler.mean_, scale=scaler.scale_,
             coef=classifier.coef_[0], intercept=classifier.intercept_[0])
