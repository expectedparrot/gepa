#!/usr/bin/env python3
"""AIME math prompt optimization using EDSL as the LLM backend for everything."""

from examples.aime_math_edsl.utils import evaluate_on_dataset, load_math_dataset, math_metric, run_llm
from gepa.optimize_anything import (
    EngineConfig,
    GEPAConfig,
    ReflectionConfig,
    SideInfo,
    optimize_anything,
)


def evaluate(candidate: str, example) -> tuple[float, SideInfo]:
    """Evaluate a candidate prompt on a single AIME example."""
    prediction = run_llm(example, candidate)
    score, feedback = math_metric(example, prediction)

    side_info = {
        "score": score,
        "input": example["input"],
        "prompt": candidate,
        "output": prediction["answer"],
        "reasoning": prediction.get("reasoning", ""),
        "execution_feedback": feedback,
    }

    return score, side_info


def main():
    initial_prompt = "Solve the math problem carefully. Break down the steps and provide the final answer as a single number."

    trainset, valset, testset = load_math_dataset()

    gepa_config = GEPAConfig(
        engine=EngineConfig(
            run_dir="outputs/aime_math_edsl",
            max_metric_calls=50,
            track_best_outputs=True,
            parallel=True,
            max_workers=8,
            cache_evaluation=True,
        ),
        reflection=ReflectionConfig(
            reflection_lm="gpt-4o-mini",
        ),
    )

    result = optimize_anything(
        seed_candidate=initial_prompt,
        evaluator=evaluate,
        dataset=trainset,
        valset=valset,
        config=gepa_config,
    )

    print("\nEvaluating Baseline (Initial Prompt)...")
    baseline_score = evaluate_on_dataset(initial_prompt, testset)

    print("\nEvaluating Best Optimized Prompt...")
    best_prompt = result.best_candidate
    print(f"Best Prompt Found:\n{best_prompt}")

    optimized_score = evaluate_on_dataset(best_prompt, testset)

    print(f"Baseline Score: {baseline_score:.2%}")
    print(f"Optimized Score: {optimized_score:.2%}")
    print(f"Improvement: {optimized_score - baseline_score:.2%}")


if __name__ == "__main__":
    main()
