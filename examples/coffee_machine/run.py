#!/usr/bin/env python

from random import Random
from typing import override

import polars as pl

import flowcean.cli
from flowcean.aalpy import RPNIMealyLearner
from flowcean.core import Metric, evaluate_offline, learn_offline
from flowcean.polars import DataFrame, TrainTestSplit

ACTIONS = ("water", "pod", "button", "clean")
NEXT_STATE = {
    "empty": {
        "water": "water_only",
        "pod": "pod_only",
        "button": "error",
        "clean": "empty",
    },
    "water_only": {
        "water": "water_only",
        "pod": "ready",
        "button": "error",
        "clean": "empty",
    },
    "pod_only": {
        "water": "ready",
        "pod": "pod_only",
        "button": "error",
        "clean": "empty",
    },
    "ready": {
        "water": "ready",
        "pod": "ready",
        "button": "served",
        "clean": "empty",
    },
    "served": {
        "water": "error",
        "pod": "error",
        "button": "error",
        "clean": "empty",
    },
    "error": {
        "water": "error",
        "pod": "error",
        "button": "error",
        "clean": "error",
    },
}


def _generate_traces() -> pl.DataFrame:
    """Generate 100 reproducible 20-step traces, starting empty each time."""
    rng = Random(42)
    inputs = []
    outputs = []
    output_by_state = {"served": "coffee!", "error": "error"}
    for _ in range(100):
        state = "empty"
        input_word = [rng.choice(ACTIONS) for _ in range(20)]
        output_word = []
        for action in input_word:
            state = NEXT_STATE[state][action]
            output_word.append(output_by_state.get(state, "ok"))
        inputs.append(input_word)
        outputs.append(output_word)
    return pl.DataFrame({"input": inputs, "output": outputs})


class TraceAccuracy(Metric):
    """Fraction of completely correct output words."""

    @override
    def _compute(self, true: pl.LazyFrame, predicted: pl.LazyFrame) -> float:
        expected = true.collect().to_series()
        actual = predicted.collect().to_series()
        return sum((expected == actual).to_list()) / len(expected)


def main() -> None:
    flowcean.cli.initialize()

    data = DataFrame(_generate_traces())
    train, test = TrainTestSplit(ratio=0.8).split(data)

    learner = RPNIMealyLearner()
    inputs = ["input"]
    outputs = ["output"]

    model = learn_offline(
        train,
        learner,
        inputs,
        outputs,
    )

    report = evaluate_offline(
        model,
        test,
        inputs,
        outputs,
        [TraceAccuracy()],
    )
    print(report)


if __name__ == "__main__":
    main()
