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
            with patch("builtins.print") as message:
                drawer.classify_result(x, y, classifier)
                drawer.cluster_drawer(x, y, np.zeros((2, cols)))
            self.assertEqual(message.call_count, 2)
            for call in message.call_args_list:
                self.assertIn(str(x.shape), call.args[0])
        classifier.predict.assert_not_called()
        self.show.assert_not_called()

    def test_three_classes_have_distinct_sample_colors(self):
        classifier = Mock()
        classifier.predict.side_effect = lambda x: np.digitize(x.iloc[:, 0], [0, 0.2])
        x = pd.DataFrame({"x": [-0.1, 0.1, 0.3], "y": [0, 0.1, 0.2]})
        drawer.classify_result(x, pd.Series([0, 1, 2]), classifier)
        points = [p for p in plt.gca().collections if p.get_label() in {"0", "1", "2"}]
        self.assertEqual(len({tuple(p.get_facecolors()[0]) for p in points}), 3)

    def assert_class_colors(self, labels, predicted):
        x = pd.DataFrame({"x": np.arange(len(labels)) / 10, "y": 0})
        classifier = Mock()
        classifier.predict.side_effect = lambda grid: np.resize(predicted, len(grid))
        with patch.object(plt, "contourf", wraps=plt.contourf) as contour:
            drawer.classify_result(x, pd.Series(labels), classifier)

        classes = sorted(set(labels) | set(predicted))
        args, options = contour.call_args
        expected = [classes.index(label) for label in predicted]
        np.testing.assert_array_equal(args[2].ravel()[:len(predicted)], expected)
        np.testing.assert_array_equal(options["levels"], np.arange(len(classes) + 1) - 0.5)
        cmap = options["cmap"]
        self.assertEqual(cmap.N, len(classes))
        points = {p.get_label(): p for p in plt.gca().collections}
        for label in labels:
            color = points[str(label)].get_facecolors()[0]
            np.testing.assert_allclose(color, cmap(classes.index(label)))
        self.assertEqual(len(set(map(tuple, cmap(np.arange(cmap.N))))), len(classes))

    def test_uneven_labels_share_colors_even_when_predictions_skip_a_class(self):
        self.assert_class_colors([20, 5, 10], [10, 20])

    def test_string_labels_share_colors(self):
        self.assert_class_colors(["dog", "cat"], ["dog", "cat"])

    def test_prediction_can_include_a_class_missing_from_samples(self):
        self.assert_class_colors([0, 10], [10, 1, 0])

    def test_more_than_twenty_classes_have_distinct_colors(self):
        self.assert_class_colors(list(range(21)), list(reversed(range(21))))

    def test_explicit_foreground_and_background_palettes_keep_class_order(self):
        x = pd.DataFrame({"x": [0, 0.1], "y": [0, 0.1]})
        classifier = Mock()
        classifier.predict.side_effect = lambda grid: np.where(grid.iloc[:, 0] > 0, 10, 5)
        with patch.object(plt, "contourf", wraps=plt.contourf) as contour:
            drawer.classify_result(x, pd.Series([10, 5]), classifier,
                                   fg_color=["red", "blue"], bg_color=["cyan", "lime", "gray"])
        background = contour.call_args.kwargs["cmap"]
        np.testing.assert_allclose(background([0, 1]), matplotlib.colors.to_rgba_array(["cyan", "lime"]))
        self.assertEqual(background.N, 2)
        points = {p.get_label(): p for p in plt.gca().collections}
        for label, color in [("5", "red"), ("10", "blue")]:
            np.testing.assert_allclose(points[label].get_facecolors()[0], matplotlib.colors.to_rgba(color))

    def test_chinese_legends_use_available_font_without_changing_defaults(self):
        x = pd.DataFrame({"x": [0, 0.1], "y": [0, 0.1]})
        y = pd.Series(["甲", "乙"])
        classifier = Mock()
        classifier.predict.side_effect = lambda grid: np.resize(y, len(grid))
        previous = list(plt.rcParams["font.family"])
        with patch.object(font_manager, "get_font_names", return_value=["Microsoft JhengHei"]):
            for plot, args in [
                (drawer.classify_result, (x, y, classifier)),
                (drawer.cluster_drawer, (x, y, x.values)),
                (drawer.epochs_metrics_plot, ({"損失": [1, 0]}, ["損失"])),
            ]:
                with self.subTest(plot=plot.__name__):
                    plt.figure()
                    plot(*args)
                    texts = plt.gca().get_legend().get_texts()
                    self.assertTrue(texts)
                    for text in texts:
                        self.assertEqual(text.get_fontproperties().get_family(), ["Microsoft JhengHei"])
                    self.assertEqual(plt.rcParams["font.family"], previous)

    def test_explicit_legend_font_overrides_autodetection(self):
        with patch.object(font_manager, "get_font_names", return_value=["Microsoft JhengHei"]):
            drawer.epochs_metrics_plot({"損失": [1]}, ["損失"], font="DejaVu Sans")
        self.assertEqual(plt.gca().get_legend().get_texts()[0].get_fontfamily(), ["DejaVu Sans"])

    def test_missing_chinese_font_keeps_default_family(self):
        previous = list(plt.rcParams["font.family"])
        with patch.object(font_manager, "get_font_names", return_value=[]):
            drawer.epochs_metrics_plot({"損失": [1]}, ["損失"], title="訓練")
        self.assertEqual(plt.gca().title.get_fontfamily(), previous)
        self.assertEqual(plt.gca().get_legend().get_texts()[0].get_fontfamily(), previous)
        self.assertEqual(plt.rcParams["font.family"], previous)

    def test_chinese_label_uses_available_font_without_changing_defaults(self):
        previous = list(plt.rcParams["font.sans-serif"])
        with patch.object(font_manager, "get_font_names", return_value=["Microsoft JhengHei"]):
            drawer.sample_model(sample_data=([1], [2]), xlabel="年齡")
        self.assertEqual(plt.gca().xaxis.label.get_fontfamily(), ["Microsoft JhengHei"])
        self.assertEqual(plt.rcParams["font.sans-serif"], previous)

    def test_explicit_font_overrides_autodetection(self):
        drawer.sample_model(sample_data=([1], [2]), title="樣本", font="DejaVu Sans")
        self.assertEqual(plt.gca().title.get_fontfamily(), ["DejaVu Sans"])
