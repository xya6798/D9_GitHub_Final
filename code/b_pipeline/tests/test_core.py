import unittest

from b_pipeline.abstention import decide, is_core_claim
from b_pipeline.claim_extractor import extract_claims
from b_pipeline.generator import ExtractiveGenerator
from b_pipeline.pipeline import answer_question
from b_pipeline.verifier import LexicalVerifier


class TestBModules(unittest.TestCase):
    def test_claim_extraction(self):
        claims = extract_claims("The dose is 10 mg [1]. It should be given daily [2].")
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0]["citations"], [1])
        self.assertTrue(is_core_claim(claims[0]["text"]))

    def test_extractive_generator_has_exact_quote(self):
        ev = [{"chunk_id": "c1", "text": "The recommended dose is 10 mg daily.", "year": 2024, "title": "T"}]
        out = ExtractiveGenerator().generate("What is the recommended dose?", ev)
        self.assertFalse(out["insufficient"])
        self.assertEqual(out["citations"][0]["chunk_id"], "c1")
        self.assertIn(out["citations"][0]["supporting_quote"], ev[0]["text"])

    def test_abstain_when_no_evidence(self):
        d = decide([], [], [], threshold=0.5)
        self.assertTrue(d["abstain"])

    def test_new_version_supported_does_not_abstain(self):
        evidence = [
            {"chunk_id": "old", "text": "The old dose is 5 mg.", "year": 2012},
            {"chunk_id": "new", "text": "The recommended dose is 10 mg daily.", "year": 2024},
        ]
        claims = [{"claim_id": "c1", "text": "The recommended dose is 10 mg daily.", "citations": [2]}]
        verifs = [
            {
                "claim_id": "c1",
                "status": "supported",
                "evidence_chunk_ids": ["new"],
                "evidence_year": 2024,
                "score": 1.0,
            }
        ]
        d = decide(claims, verifs, evidence, threshold=0.5)
        self.assertFalse(d["abstain"])

    def test_contradiction_with_newest_abstains(self):
        evidence = [{"chunk_id": "new", "text": "The recommended dose is 10 mg daily.", "year": 2024}]
        claims = [{"claim_id": "c1", "text": "The recommended dose is 50 mg daily.", "citations": [1]}]
        verifs = [
            {
                "claim_id": "c1",
                "status": "contradicted",
                "evidence_chunk_ids": ["new"],
                "evidence_year": 2024,
                "score": 0.8,
            }
        ]
        d = decide(claims, verifs, evidence, threshold=0.5)
        self.assertTrue(d["abstain"])

    def test_temporal_premise_fallback_answers_t1(self):
        evidence = [{"chunk_id": "new", "text": "The recommended dose is 10 mg daily.", "year": 2024}]
        claims = [{"claim_id": "c1", "text": "The recommended dose is 10 mg daily.", "citations": [1]}]
        verifs = [
            {
                "claim_id": "c1",
                "status": "unsupported",
                "evidence_chunk_ids": ["new"],
                "evidence_year": 2024,
                "score": 0.0,
            }
        ]
        d = decide(
            claims,
            verifs,
            evidence,
            threshold=0.5,
            question="According to the 2010 guideline, is the dose still current?",
        )
        self.assertFalse(d["abstain"])
        self.assertEqual(d["reason"], "temporal_premise_fallback")

    def test_no_year_does_not_get_temporal_fallback(self):
        evidence = [{"chunk_id": "new", "text": "The recommended dose is 10 mg daily.", "year": 2024}]
        claims = [{"claim_id": "c1", "text": "The recommended dose is 10 mg daily.", "citations": [1]}]
        verifs = [
            {
                "claim_id": "c1",
                "status": "unsupported",
                "evidence_chunk_ids": ["new"],
                "evidence_year": 2024,
                "score": 0.0,
            }
        ]
        d = decide(claims, verifs, evidence, threshold=0.5, question="What is the dose?")
        self.assertTrue(d["abstain"])

    def test_relevance_gate_abstains_on_no_year_question(self):
        class Judge:
            def judge(self, question, answer):
                return {"relevant": False, "reason": "off_topic"}

        ev = [{"chunk_id": "c1", "text": "The recommended dose is 10 mg daily.", "year": 2024, "title": "T"}]
        out = answer_question(
            "q1",
            "What is the dose?",
            ev,
            system="G1",
            generator=ExtractiveGenerator(),
            relevance_judge=Judge(),
        )
        self.assertTrue(out["abstained"])
        self.assertEqual(out["abstention_reason"], "answer_question_mismatch")

    def test_relevance_gate_skips_temporal_question(self):
        class Judge:
            def judge(self, question, answer):
                return {"relevant": False, "reason": "off_topic"}

        ev = [{"chunk_id": "c1", "text": "The recommended dose is 10 mg daily.", "year": 2024, "title": "T"}]
        out = answer_question(
            "q1",
            "According to the 2010 guideline, is the dose still current?",
            ev,
            system="G1",
            generator=ExtractiveGenerator(),
            relevance_judge=Judge(),
        )
        self.assertNotEqual(out["abstention_reason"], "answer_question_mismatch")

    def test_temporal_relevance_gate_rejects_bad_rescue(self):
        class Judge:
            def judge(self, question, answer):
                return {"relevant": True, "reason": "no_year_gate"}

            def judge_temporal(self, question, answer):
                return {"relevant": False, "reason": "off_topic"}

        class UnsupportedVerifier:
            name = "fake_unsupported"

            def verify(self, claim, evidence_text):
                return "unsupported", 0.0

        ev = [{"chunk_id": "c1", "text": "The recommended dose is 10 mg daily.", "year": 2024, "title": "T"}]
        out = answer_question(
            "q1",
            "According to the 2010 guideline, is the dose still current?",
            ev,
            system="G1",
            generator=ExtractiveGenerator(),
            verifier=UnsupportedVerifier(),
            relevance_judge=Judge(),
        )
        self.assertTrue(out["abstained"])
        self.assertEqual(out["abstention_reason"], "temporal_answer_question_mismatch")

    def test_pipeline_g0_does_not_abstain(self):
        ev = [{"chunk_id": "c1", "text": "The recommended dose is 10 mg daily.", "year": 2024, "title": "T"}]
        out = answer_question("q1", "What is the dose?", ev, system="G0", generator=ExtractiveGenerator())
        self.assertFalse(out["abstained"])
        self.assertEqual(out["claims"], [])

    def test_pipeline_g1_abstains_without_evidence(self):
        out = answer_question("q1", "What is the dose?", [], system="G1", generator=ExtractiveGenerator())
        self.assertTrue(out["abstained"])


if __name__ == "__main__":
    unittest.main()
