"""Normalisation, and the real model's notion of similarity."""

from __future__ import annotations

import numpy as np

from src.embeddings import normalize_rows


def test_normalize_rows_handles_zero_vector():
    normalised = normalize_rows(np.zeros((1, 4), dtype=np.float32))

    np.testing.assert_array_equal(normalised, np.zeros((1, 4), dtype=np.float32))


def test_real_model_places_paraphrases_closer_than_unrelated_text(real_embedder):
    question = "how do I reset my password"
    paraphrase = "I forgot my password and want to set a new one"
    unrelated = "the courier charges extra for bulky furniture"

    question_vector, paraphrase_vector, unrelated_vector = real_embedder.embed_documents(
        [question, paraphrase, unrelated]
    )

    assert question_vector.shape == (real_embedder.dimension,)
    similar = float(question_vector @ paraphrase_vector)
    different = float(question_vector @ unrelated_vector)
    assert similar > different + 0.2
