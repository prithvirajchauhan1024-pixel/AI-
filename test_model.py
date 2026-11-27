import unittest

from model import predict


SAMPLE = {
    "pregnancies": 1,
    "glucose": 120,
    "bloodPressure": 72,
    "insulin": 80,
    "bmi": 28.5,
    "pedigree": 0.35,
    "age": 35,
}


class PredictionModelTests(unittest.TestCase):
    def test_prediction_returns_bounded_score_and_quantum_measurements(self):
        result = predict(SAMPLE)

        self.assertIsInstance(result["score"], float)
        self.assertGreater(result["score"], 0)
        self.assertLess(result["score"], 1)
        self.assertEqual(len(result["quantumFeatures"]["z"]), 4)
        self.assertEqual(len(result["quantumFeatures"]["zz"]), 6)
        self.assertEqual(result["model"]["statevectorAmplitudes"], 16)
        self.assertEqual(result["model"]["status"], "illustrative-untrained")
        self.assertTrue(all(-1 <= value <= 1 for value in result["quantumFeatures"]["z"]))

    def test_prediction_and_quantum_features_change_with_inputs(self):
        baseline = predict(SAMPLE)
        changed = predict({**SAMPLE, "glucose": 250})

        self.assertNotEqual(changed["score"], baseline["score"])
        self.assertNotEqual(
            changed["quantumFeatures"]["z"][1],
            baseline["quantumFeatures"]["z"][1],
        )

    def test_prediction_rejects_missing_non_numeric_and_out_of_range_values(self):
        with self.assertRaisesRegex(TypeError, "seven numeric feature values"):
            predict(None)
        with self.assertRaisesRegex(ValueError, "glucose must be a number"):
            predict({**SAMPLE, "glucose": "120"})
        with self.assertRaisesRegex(ValueError, "age must be a number from 18 to 100"):
            predict({**SAMPLE, "age": 17})
        with self.assertRaisesRegex(ValueError, "glucose must be a number"):
            predict({**SAMPLE, "glucose": True})
        with self.assertRaisesRegex(ValueError, "glucose must be a number"):
            predict({**SAMPLE, "glucose": 10**1000})


if __name__ == "__main__":
    unittest.main()
