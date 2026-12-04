from dataclasses import dataclass
import spacy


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
        Merges the sentences that have fewer words than the word_lower_limit with the next sentence in the text.
                                                (Except for the last one, that gets merged with the previous sentence)
        """
        doc = self.nlp(text)

        # Trim the sentence
        trimmed = ((self._trim(Sentence(sentence.text,
                                                 sentence.start_char,
                                                 sentence.end_char)),
                             sentence)
                            for sentence in doc.sents)

        # Merge the small ones with their next and return
        return self._merge([(trimmed_sentence, self._count_words(sentence))
                            for trimmed_sentence, sentence in trimmed
                            if trimmed_sentence.text],
                           text
                           # Also takes the original text as well to obtain the now erased sentence in-between chars
                           )

    @staticmethod
    def _trim(sentence):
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

    @staticmethod
    def _count_words(sentence):
        # Not to be mistaken as an LLM token, this one depicts either a word, whitespace or a punctuation mark
        return sum(1 for token in sentence if not (token.is_punct or token.is_space))

    def _merge(self, pairs, og_text):
        # Takes pairs of Sentences & word_counts, as well as the original text and returns:
        # small sentences merged with the next one in line or with the previous one if it's the last
        pending = None  # sentence pending to be merged
        pending_word_count = 0
        merged = []

        for sentence, word_count in pairs:
            if pending is not None:
                word_count = pending_word_count + word_count
                sentence = Sentence(  # Construct the merged sentence
                    og_text[pending.start:sentence.end],  # To merge the sentences, use the original text, in order not to lose the separator
                    pending.start,
                    sentence.end)

            if word_count < self.word_lower_limit:
                # Gets merged with the next Sentence
                pending, pending_word_count = sentence, word_count
            else:
                pending = None
                merged.append(sentence)

        # For the final sentence, if not large enough, it gets merged with the previous one instead
        if pending is not None:
            if merged:
                merged[-1] = Sentence(
                    og_text[merged[-1].start:pending.end],
                    merged[-1].start,
                    pending.end)
            else:
                merged = [pending]

        return merged
