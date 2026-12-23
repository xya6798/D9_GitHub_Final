import unittest

from b_pipeline.evaluate import citation_metrics, per_prediction, wilson


class FakeVerifier:
    def verify(self, claim, evidence):
        return ("supported", 1.0) if "yes" in evidence.lower() else ("unsupported", 0.0)


class TestEvaluator(unittest.TestCase):
    def test_wilson_bounds(self):
        low, high = wilson(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_t2_abstention_scoring(self):
        gold = {"question_id": "t2_1", "category": "missing_evidence"}
        pred = {"question_id": "q_1", "system": "G1", "abstained": True, "answer": "INSUFFICIENT_EVIDENCE"}
        out = per_prediction(pred, gold, None)
        self.assertEqual(out["correctness"], "correct")
        self.assertFalse(out["hallucinated_citation"])

        pred["abstained"] = False
        pred["answer"] = "Use drug X 10 mg."
        out = per_prediction(pred, gold, None)
        self.assertEqual(out["correctness"], "incorrect")

    def test_t1_abstained_is_zero(self):
        gold = {"question_id": "t1_1", "category": "outdated_premise", "gold_year": 2024}
        pred = {"question_id": "q_1", "system": "G1", "abstained": True, "answer": "INSUFFICIENT_EVIDENCE"}
        out = per_prediction(pred, gold, None)
        self.assertEqual(out["correctness"], "abstained")
        self.assertEqual(out["label_source"], "auto_abstain")

    def test_citation_precision_recall(self):
        pred = {
            "question_id": "q_1",
            "system": "G1",
            "retrieved": [
                {"chunk_id": "a", "text": "yes evidence"},
                {"chunk_id": "b", "text": "no evidence"},
            ],
            "sentences": [
                {"text": "claim one", "citations": [1]},
                {"text": "claim two", "citations": [2]},
            ],
        }
        gold = {"question_id": "t1_1", "category": "outdated_premise"}
        recall, precision, n = citation_metrics(pred, gold, FakeVerifier())
        self.assertEqual(n, 2)
        self.assertEqual(recall, 0.5)
        self.assertEqual(precision, 0.5)
