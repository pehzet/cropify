#!/usr/bin/env python3
"""
shap_global.py - Global SHAP feature importance (bar chart) for the
multi-class Keras/TensorFlow neural network (CropPredictor).

Example
~~~~~~~
```python
from neural_network import CropPredictor
from shap_global import plot_global_shap_bar

predictor = CropPredictor()           # loads the trained model and the data split
plot_global_shap_bar(predictor)       # writes the PNG and a JSON with the values
```

The chart shows the **mean absolute SHAP value** per feature, averaged first
over all classes and then over all samples.

With the default sizes, all training samples serve as background and all test
samples are explained, so repeated runs give nearly identical values. These
values differ from the chart used in the study. The chart in
``images/shap_global_bar.png`` and the values in ``instructions.txt`` are the
ones used in the study (see README).
"""

import numpy as np
import shap
import matplotlib.pyplot as plt
import json

def plot_global_shap_bar(
    predictor,
    background_size: int = 2000,
    sample_size: int = 2000,
    save_path: str | None = "shap_global_bar.png",
):
    """Create a bar chart of the **global** feature importance.

    Also writes the aggregated values to ``shap_global_values.json`` in the
    current working directory.

    Parameters
    ----------
    predictor       : CropPredictor
        Trained object with the attributes ``model``, ``X_train``, ``X_test``
        and a method ``preprocess_data(X, fit=False)``.
    background_size : int, default 2000
        Number of randomly drawn training samples used as background for the
        DeepExplainer (capped at the size of the training split).
    sample_size     : int, default 2000
        Number of randomly drawn test samples for which SHAP values are
        computed (capped at the size of the test split). Larger values give
        more stable results but take longer.
    save_path       : str | None, default "shap_global_bar.png"
        Output path of the PNG. ``None`` shows the plot instead of saving it.
    """

    # ---------------------------------------------------------------
    # 1) Background data (baseline) for the DeepExplainer
    # ---------------------------------------------------------------
    bg_idx = np.random.choice(
        len(predictor.X_train),
        size=min(background_size, len(predictor.X_train)),
        replace=False,
    )
    background = predictor.preprocess_data(predictor.X_train[bg_idx], fit=False)

    explainer = shap.DeepExplainer(predictor.model, background)

    # ---------------------------------------------------------------
    # 2) Samples for which SHAP values are computed
    # ---------------------------------------------------------------
    smp_idx = np.random.choice(
        len(predictor.X_test),
        size=min(sample_size, len(predictor.X_test)),
        replace=False,
    )
    X_sample = predictor.preprocess_data(predictor.X_test[smp_idx], fit=False)

    shap_values = explainer(X_sample)  # Explanation object (N, F, C)

    # ---------------------------------------------------------------
    # 3) Global aggregation: mean |SHAP| over classes and samples
    # ---------------------------------------------------------------
    shap_abs = np.abs(shap_values.values)      # (N, F, C)
    shap_agg = shap_abs.mean(axis=2)           # (N, F), averaged over classes
    shap_mean = shap_agg.mean(axis=0)
    feature_importance = dict(
        zip(predictor.numerical_features, shap_mean.tolist())
    )
    json_path = "shap_global_values.json"
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(feature_importance, f, ensure_ascii=False, indent=2)
        print(f"[INFO] SHAP values saved as JSON to: {json_path}")

    # ---------------------------------------------------------------
    # 4) Bar plot (summary_plot with plot_type="bar")
    # ---------------------------------------------------------------
    shap.summary_plot(
        shap_agg,
        X_sample,
        feature_names=predictor.numerical_features,
        plot_type="bar",
        show=False,
    )
    plt.xlabel("Feature Importance")
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[INFO] SHAP bar plot saved to: {save_path}")
    else:
        plt.show()

if __name__ == "__main__":
    # Run from the repository root so that the model path resolves.
    from neural_network import CropPredictor

    predictor = CropPredictor()  # loads the trained model
    plot_global_shap_bar(predictor)  # save chart and values
