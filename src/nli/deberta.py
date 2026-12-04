"""
Inference of Microsoft's DeBERTa (Decoding-enhanced BERT with disentangled Attention)

For each word the model stores its meaning and position separately, so that it can understand their connection more accurately.
In this implementation the v3 base (=medium-sized) version will be used: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli

This model was additionally fine-tuned for NLI on 3 datasets: MNLI, FEVER and ANLI.
"""

import warnings
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.nli.base import NLI, NLIScores


class DeBERTa(NLI):

    def __init__(self, model_name='MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli', batch_size=8, device='cpu'):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.label2id = self.model.config.label2id  # {'entailment': 0, 'neutral': 1, 'contradiction': 2}
        self.max_length = self.model.config.max_position_embeddings  # the maximum token length for each pair

    def get_scores(self, pairs):
        # Calculate the scores for each batch separately
        scores = []
        cut_count = 0
        for batch_start in range(0, len(pairs), self.batch_size):
            batch_scores, batch_cut_count = self._get_batch_scores(pairs[batch_start:batch_start + self.batch_size])
            scores.extend(batch_scores)
            cut_count += batch_cut_count

        if cut_count:
            # Notify the user if any premises have been cut off the inputs by the tokenizer
            warnings.warn(f'{cut_count} out of {len(pairs)} premise(s) have been cut off, as their pair was '
                          f'longer than the set limit of {self.max_length} tokens')
        return scores

    def _get_batch_scores(self, pairs):

        # 0. split the pairs of premise, hypothesis into distinct lists to load on to the tokenizer
        premises = [premise for premise, _ in pairs]
        hypotheses = [hypothesis for _, hypothesis in pairs]

        # 1. Tokenizer
        """
        The result of calling the tokenizer is a dict that consists of 3 arrays: 
        
             1. input_ids 
             (token id in the tokenizer's vocab)
             
             2. attention_mask 
             (binary: 1 for real tokens, 0 for padding)
             
             3.
             token_type_ids 
             (binary: 0 for premise, 1 for hypothesis)
        """
        inputs = self.tokenizer(premises,
                                hypotheses,
                                padding=True,               # Pad each pair to the longest one in the batch
                                truncation='only_first',    # If pair length > max_length (512 tokens) => cut only the premise
                                max_length=self.max_length,
                                return_tensors='pt')        # So that the arrays are torch tensors

        # A pair that is exactly max_length tokens long without being cut is also counted (rare)
        cut_count = (self.max_length == inputs['attention_mask'].sum(dim=1)).sum().item()

        # 2. Model. Pass the tokenizer's generated arrays into the model and store the logits after running the NN
        with torch.no_grad():
            logits = self.model(**inputs.to(self.device)).logits
        """
        The logits' shape is of size Nx3. 
        Where for each pair of premise-hypothesis the model has concluded on which category it leans towards.
        Each of the 3 columns stands for 1 category (entailment, neutral, contradiction).
        Each of the N rows stands for one premise-hypothesis pair, in the order they were given.
        
        Therefore logits of [
                                [2.1, 0.3, -1.5]
                                ... (N)
                                ]
                                
                                for the 0th pair, the model concludes that the hypothesis derives from the premise, 
                                as the logit of the entailment is significantly higher than the other two.
        """

        # 3. Softmax. Calculates the 3 probabilities by the formula softmax(x_i) = e^(x_i) / (e^(x_1) + e^(x_2) + e^(x_3))
        scores = [NLIScores(
            entailment=pair_probabilities[self.label2id['entailment']],
            contradiction=pair_probabilities[self.label2id['contradiction']],
            neutral=pair_probabilities[self.label2id['neutral']],
        ) for pair_probabilities in torch.softmax(logits, dim=1).tolist()]

        return scores, cut_count