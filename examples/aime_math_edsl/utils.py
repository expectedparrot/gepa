"""AIME math utilities using EDSL instead of dspy for LLM calls."""

import random
import re

from datasets import load_dataset

from gepa.edsl_lm import EDSLLM

# Shared task LM — used for solving math problems
_task_lm = EDSLLM("gpt-4o-mini", temperature=1.0)


def run_llm(example: dict, prompt: str) -> dict:
    """Run the LLM on a single example with the given system prompt."""
    user_msg = f"{prompt}\n\nProblem:\n{example['input']}\n\nThink step by step, then give your final answer as a single integer on the last line."
    response = _task_lm(user_msg)

    # Extract the last number in the response as the answer
    answer = _extract_answer(response)
    return {"answer": answer, "reasoning": response}


def _extract_answer(text: str) -> str:
    """Extract the final integer answer from LLM response."""
    numbers = re.findall(r"-?\d+", text)
    if numbers:
        return numbers[-1]
    return text.strip().split("\n")[-1].strip()


def math_metric(example: dict, prediction: dict) -> tuple[float, str]:
    """Compute score and detailed feedback for math problems."""
    correct_answer = int(example["answer"])
    written_solution = example.get("solution", "")
    solution_suffix = (
        f" Here's the full step-by-step solution:\n{written_solution}\n\n"
        "Think about what takeaways you can learn from this solution."
        if written_solution
        else ""
    )

    try:
        llm_answer = int(prediction["answer"])
    except (ValueError, TypeError):
        feedback_text = (
            f"The final answer must be a valid integer. You responded with '{prediction['answer']}', "
            f"which couldn't be parsed. The correct answer is '{correct_answer}'.{solution_suffix}"
        )
        return 0.0, feedback_text

    score = float(correct_answer == llm_answer)
    status = "correct" if score == 1.0 else "incorrect"
    feedback_text = f"Your answer is {status}. The correct answer is '{correct_answer}'.{solution_suffix}"
    return score, feedback_text


def load_math_dataset() -> tuple[list[dict], list[dict], list[dict]]:
    """Load AIME datasets and return train/val/test splits as plain dicts."""
    train_split: list[dict] = []
    test_split: list[dict] = []

    train_load_dataset = load_dataset("AI-MO/aimo-validation-aime", "default", split="train")
    for item in train_load_dataset:
        train_split.append({"input": item["problem"], "solution": item["solution"], "answer": item["answer"]})

    random.Random(0).shuffle(train_split)

    test_load_dataset = load_dataset("MathArena/aime_2025", "default", split="train")
    for item in test_load_dataset:
        test_split.append({"input": item["problem"], "answer": item["answer"]})

    train_size = len(train_split)
    trainset = train_split[: train_size // 2]
    valset = train_split[train_size // 2 :]
    testset = test_split

    return trainset, valset, testset


def evaluate_on_dataset(prompt: str, dataset: list[dict]) -> float:
    """Evaluate a prompt on a dataset, returning accuracy."""
    correct = 0
    for example in dataset:
        prediction = run_llm(example, prompt)
        score, _ = math_metric(example, prediction)
        correct += score
    return correct / len(dataset) if dataset else 0.0
