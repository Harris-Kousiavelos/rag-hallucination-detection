from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float


class NLI(ABC):
    """
    An NLI model takes pairs of 2 texts: premise, hypothesis
     and, for each pair, calculates 3 probabilities, that sum up to 1:
                                                    entailment (premise => hypothesis)
                                                    contradiction (premise => !hypothesis)
                                                    neutral (neither hypothesis nor !hypothesis follows from premise)
    """

    @abstractmethod
    def get_scores(self, pairs):
        # Takes a list of pairs of premise, hypothesis and returns 1 NLIScores object
        pass
