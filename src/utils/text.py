from dataclasses import dataclass
import spacy
from spacy.lang.am.examples import sentences


@dataclass
class Sentence:
    text: str
    start: int
    end: int


class SentenceSeparator:

    def __init__(self, model='en_core_web_sm', word_lower_limit=3):
        # The nlp model en_core_web_sm is used to split the text into sentences and locate the start/end positions
        self.nlp = spacy.load(model)
        self.word_lower_limit = word_lower_limit

    def split(self, text):
        """
        Splits the given text into sentences and returns a list of sentences along with their first and last+1 character positions.
        Trims the edges of each sentence where they contain gaps or newlines.
        Throws away empty sentences.
        Merges the sentences that have less words than the word_lower_limit with the next sentence in the text
        """
        doc = self.nlp(text)

        return self._merge([(self._trim(Sentence(sentence.text,
                                                 sentence.start_char,
                                                 sentence.end_char)),
                             self._count_words(sentence))
                            for sentence in doc.sents
                            if sentence.text.strip()],
                           text
                           # Also takes the original text as well to obtain the now erased sentence in-between chars
                           )

    def _trim(self, sentence):
        # Takes a Sentence object and trims sentence if it begins or ends with a gap
        l_trim = sentence.text.lstrip()  # The sentence text trimmed from the left
        lr_trim = sentence.text.strip()  # The sentence text trimmed from both left & right

        # calculate the len differences to determine, by how many characters the start and end positions need to be fluctuated
        diff_start = len(sentence.text) - len(l_trim)
        diff_end = len(l_trim) - len(lr_trim)

        return Sentence(
            lr_trim,
            sentence.start + diff_start,  # Trimmed start by getting the char difference from the left
            sentence.end - diff_end)  #  Trimmed end by getting the char difference from the right

    def _count_words(self, sentence):
        # Not to be mistaken as an LLM token, this one depicts either a word, whitespace or a punctuation mark
        return sum(1 for token in sentence if not (token.is_punct or token.is_space))

    def _merge(self, pairs, og_text):

        merge = False
        merged = []

        if len(pairs) == 1: return [pairs[0][0]] # If there is only 1 sentence, return as is

        for sentence, word_count in pairs:
            if merge:
                new_txt = small_sentence.text + og_text[small_sentence.end:sentence.start] + sentence.text
                new_start = small_sentence.start
                word_count = small_sentence_word_count + word_count
                merged_sentence = Sentence(new_txt, new_start, sentence.end)
                sentence = merged_sentence

            if word_count < self.word_lower_limit:
                # Gets merged with the next Sentence
                small_sentence = sentence
                small_sentence_word_count = word_count
                merge = True
            else:
                merge = False
                merged.append(sentence)

        # For the final sentence, if not large enough, it gets merge with the previous one instead
        if merge:
            if merged:
                new_txt = merged[-1].text + og_text[merged[-1].end:small_sentence.start] + small_sentence.text
                new_end = small_sentence.end
                merged_sentence = Sentence(new_txt, merged[-1].start, new_end)
                merged[-1] = merged_sentence
            else:
                merged = [small_sentence]

        return merged
