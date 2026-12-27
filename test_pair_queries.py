import unittest
from types import SimpleNamespace
from unittest.mock import patch

from data_utils import ACOSDataset


class Tokenizer:
    def tokenize(self, word):
        return [word]

    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))


class PairQueryTest(unittest.TestCase):
    def test_each_opinion_gets_its_own_query(self):
        args = SimpleNamespace(task="ASQP", data_type="rest15", data_path="", low_resource=1.0)
        example = {"sentence": "food good but expensive", "labels": [
            [(0, 1), "FOOD#QUALITY", (1, 2), "positive"],
            [(0, 1), "FOOD#PRICES", (3, 4), "negative"],
            [(0, 1), "FOOD#QUALITY", (-1, -1), "neutral"],
        ]}
        with patch("data_utils.getJsonl", return_value=[example]):
            dataset = ACOSDataset(Tokenizer(), args, "train")
        sample = dataset.data_samples[0]
        for field, queries in [("category", sample.category_querys),
                               ("sentiment", sample.sentiment_querys)]:
            expected = [f"[CLS] What {field} for the aspect food and the opinion {word} ? [SEP]".split()
                        for word in ("good", "expensive", "null")]
            self.assertEqual(queries, expected)
