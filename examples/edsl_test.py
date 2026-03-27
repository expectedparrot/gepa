#!/usr/bin/env python3
"""Minimal GEPA example using EDSL as the LLM backend."""

import gepa

trainset = [
    {"input": "What is 2+2?", "answer": "4", "additional_context": {}},
    {"input": "What is the capital of France?", "answer": "Paris", "additional_context": {}},
    {"input": "What color is the sky on a clear day?", "answer": "Blue", "additional_context": {}},
    {"input": "How many legs does a spider have?", "answer": "8", "additional_context": {}},
    {"input": "What planet is closest to the sun?", "answer": "Mercury", "additional_context": {}},
]

seed_prompt = {
    "system_prompt": "You are a helpful assistant. Answer questions concisely."
}

result = gepa.optimize(
    seed_candidate=seed_prompt,
    trainset=trainset,
    task_lm="openai/gpt-4o-mini",
    reflection_lm="openai/gpt-4o-mini",
    max_metric_calls=15,
)

print("Best prompt:", result.best_candidate["system_prompt"])
print("Num candidates:", result.num_candidates)
print("Total metric calls:", result.total_metric_calls)
