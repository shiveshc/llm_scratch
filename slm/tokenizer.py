from abc import ABC, abstractmethod
from collections import defaultdict
from enum import Enum
import pickle

from typing import List, Tuple, Optional, Dict

class SpecialTokens(Enum):
    UNK = '<UNK>'
    PAD = '<PAD>'
    EOS = '<EOS>'
    SOS = '<START>'
    MASK = '<MASK>'
    CLS = '<CLS>'
    SEP = '<SEP>'


class Tokenizer(ABC):
    def __init__(self):
        pass
    
    @abstractmethod
    def train(self, text:str) -> None:
        pass

    @abstractmethod
    def encode(self, txt:str) -> List[int]:
        pass

    @abstractmethod
    def decode(self, tokens:List[int]) -> str:
        pass
    
    def add_special_tokens(self):
        curr_id = max(self.id_to_vocab.keys()) + 1
        for e in SpecialTokens:
            self.id_to_vocab[curr_id] = e.value.encode('utf-8')
            self.vocab_to_id[e.value.encode('utf-8')] = curr_id
            curr_id += 1

    def save(self, path:str) -> None:
        config = vars(self)
        with open(path, 'wb') as f:
            pickle.dump(config, f)
    
    @classmethod
    def from_pretrained(cls, path:str):
        with open(path, 'rb') as f:
            return cls(**pickle.load(f))


class CharacterTokenizer(Tokenizer):
    def __init__(self, vocab_size:int) -> None:
        self.vocab_size = vocab_size

    def train(self, text:str) -> None:
        freq = defaultdict(int)
        for char in text:
            freq[char] += 1
        
        top_chars = sorted([(v, k) for k, v in freq.items()])[::-1]
        top_chars = [k for v, k in top_chars[0:self.vocab_size]]
        
        self.vocab_to_id = {k:i for i, k in enumerate(top_chars)}
        self.id_to_vocab = {v:k for k, v in self.vocab_to_id.items()}
        self.add_special_tokens()

    def encode(self, txt:str) -> List[int]:
        ids = [self.vocab_to_id[char] if char in self.vocab_to_id else self.vocab_to_id[SpecialTokens.UNK.value] for char in txt]
        return ids
    
    def decode(self, tokens:List[int]) -> str:
        txt = ''.join([self.id_to_vocab[t] for t in tokens])
        return txt


class BPETokenizer(Tokenizer):
    def __init__(self,
                 vocab_size:int,
                 id_to_vocab:Optional[Dict[int, bytes]]={},
                 vocab_to_id:Optional[Dict[bytes, int]]={},
                 merges:Optional[Dict[Tuple[int, int], int]]={}) -> None:
        self.vocab_size = vocab_size
        self.id_to_vocab = id_to_vocab
        self.vocab_to_id = vocab_to_id
        self.merges = merges
    
    def get_most_freq_bpe(self, tokens:List[int]) -> Tuple[int, int, int]:
        cnt = defaultdict(int)
        for i in range(len(tokens) - 1):
            cnt[(tokens[i], tokens[i + 1])] += 1
        
        max_freq = max(cnt.values())
        for k in cnt:
            if cnt[k] == max_freq:
                return k[0], k[1], max_freq

    def train(self, txt:str) -> None:
        curr_id = 1
        for char in txt:
            curr_b = char.encode('utf-8')
            if curr_b not in self.vocab_to_id:
                self.id_to_vocab[curr_id] = curr_b
                self.vocab_to_id[curr_b] = curr_id
                curr_id += 1
        tokens = [self.vocab_to_id[char.encode('utf-8')] for char in txt]
        vocab_cnt = len(self.id_to_vocab)
        curr_id = vocab_cnt + 1
        
        while vocab_cnt < self.vocab_size and len(tokens) >= 2:
            b1, b2, f = self.get_most_freq_bpe(tokens)
            if f == 1:
                break
            print(f'merging ({self.id_to_vocab[b1]}, {b1}) and ({self.id_to_vocab[b2]}, {b2}) to ({self.id_to_vocab[b1] + self.id_to_vocab[b2]}, {curr_id}), freq = {f}')
            self.merges[(b1, b2)] = curr_id
            self.id_to_vocab[curr_id] = self.id_to_vocab[b1] + self.id_to_vocab[b2]
            self.vocab_to_id[self.id_to_vocab[b1] + self.id_to_vocab[b2]] = curr_id
            new_tokens = []
            p0 = 0
            while p0 < len(tokens):
                if p0 + 1 < len(tokens) and tokens[p0] == b1 and tokens[p0 + 1] == b2:
                    new_tokens.append(curr_id)
                    p0 += 2
                else:
                    new_tokens.append(tokens[p0])
                    p0 += 1
            tokens = new_tokens
            curr_id += 1
            vocab_cnt += 1
        
        self.add_special_tokens()
    
    def encode(self, txt:str) -> List[int]:
        tokens = [self.vocab_to_id[char.encode('utf-8')] if char.encode('utf-8') in self.vocab_to_id else self.vocab_to_id[SpecialTokens.UNK.value.encode('utf-8')] for char in txt]
        for m in self.merges:
            new_tokens = []
            p0 = 0
            while p0 < len(tokens):
                if p0 + 1 < len(tokens) and (tokens[p0], tokens[p0 + 1]) == m:
                    new_tokens.append(self.merges[m])
                    p0 += 2
                else:
                    new_tokens.append(tokens[p0])
                    p0 += 1
            tokens = new_tokens
        return tokens
    
    def decode(self, tokens:List[int]) -> str:
        txt = b''.join([self.id_to_vocab[t] for t in tokens])
        return txt.decode('utf-8')
    
    def print_tokens(self, tokens:List[int]) -> None:
        for t in tokens:
            print(self.id_to_vocab[t].decode('utf-8'), end='|')
