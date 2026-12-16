from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
# A detected piece of the answer
class Span:
    start: int
    end: int
    score: float


@dataclass
# The detector's output
class Prediction:
    example_id: str
    grade: float
    spans: list[Span]


class Detector(ABC):
    # Base class of a Detector to be inherited by each of the 5 types of detection algorithms
    @abstractmethod
    def detect(self, example):
        pass

    def detect_all(self, examples):
        # Runs detect on each Example and returns the Predictions in the same order
        return [self.detect(example) for example in examples]