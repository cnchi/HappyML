import unittest
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd

import model_drawer as drawer


class PlotTests(unittest.TestCase):
    def setUp(self):
        defaults = matplotlib.rc_context()
        defaults.__enter__()
        self.addCleanup(defaults.__exit__, None, None, None)
        show = patch.object(plt, "show")
        self.show = show.start()
        self.addCleanup(show.stop)
        self.addCleanup(plt.close, "all")

    def test_invalid_feature_counts_skip_prediction(self):
        classifier = Mock()
        y = pd.Series([0, 1])
        for cols in (1, 3):
            x = pd.DataFrame(np.zeros((2, cols)))
            drawer.classify_result(x, y, classifier)
            drawer.cluster_drawer(x, y, np.zeros((2, cols)))
        classifier.predict.assert_not_called()
        self.show.assert_not_called()

    def test_three_classes_have_distinct_sample_colors(self):
        classifier = Mock()
        classifier.predict.side_effect = lambda x: np.digitize(x.iloc[:, 0], [0, 0.2])
        x = pd.DataFrame({"x": [-0.1, 0.1, 0.3], "y": [0, 0.1, 0.2]})
        drawer.classify_result(x, pd.Series([0, 1, 2]), classifier)
        points = [p for p in plt.gca().collections if p.get_label() in {"0", "1", "2"}]
        self.assertEqual(len({tuple(p.get_facecolors()[0]) for p in points}), 3)

    def test_chinese_label_uses_available_font_without_changing_defaults(self):
        previous = list(plt.rcParams["font.sans-serif"])
        with patch.object(font_manager, "get_font_names", return_value=["Microsoft JhengHei"]):
            drawer.sample_model(sample_data=([1], [2]), xlabel="年齡")
        self.assertEqual(plt.gca().xaxis.label.get_fontfamily(), ["Microsoft JhengHei"])
        self.assertEqual(plt.rcParams["font.sans-serif"], previous)

    def test_explicit_font_overrides_autodetection(self):
        drawer.sample_model(sample_data=([1], [2]), title="樣本", font="DejaVu Sans")
        self.assertEqual(plt.gca().title.get_fontfamily(), ["DejaVu Sans"])
