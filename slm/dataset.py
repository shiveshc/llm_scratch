import torch
import torch.nn as nn
import random
from torch.utils.data import Dataset

from slm.tokenizer import SpecialTokens


class CausalLMData(Dataset):
    def __init__(self, dataset, tokenizer, max_seq_len):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        self.sos = self.tokenizer.vocab_to_id[SpecialTokens.SOS.value.encode('utf-8')]
        self.eos = self.tokenizer.vocab_to_id[SpecialTokens.EOS.value.encode('utf-8')]
        self.pad = self.tokenizer.vocab_to_id[SpecialTokens.PAD.value.encode('utf-8')]

    def collate_fn(self, batch):
        input_ids = [torch.tensor(i) for i, l in batch]
        labels = [torch.tensor(l) for i, l in batch]

        input_ids = nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.pad)
        labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

        attention_mask = (input_ids != self.pad).type(torch.long)
        return {
            'input_ids':input_ids, 
            'attention_mask':attention_mask, 
            'labels':labels
            }

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        sample = self.dataset[index]['text']
        sample = [self.sos] + self.tokenizer.encode(sample) + [self.eos]
        input_ids = sample[0:self.max_seq_len]
        labels = sample[1:self.max_seq_len + 1]
        if len(labels) < len(input_ids):
            labels.append(-100)

        return input_ids, labels


class BERTData(Dataset):
    def __init__(self, dataset, tokenizer, max_seq_len):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        self.mask = self.tokenizer.vocab_to_id[SpecialTokens.MASK.value.encode('utf-8')]
        self.pad = self.tokenizer.vocab_to_id[SpecialTokens.PAD.value.encode('utf-8')]

    def collate_fn(self, batch):
        input_ids = [torch.tensor(i) for i, l in batch]
        labels = [torch.tensor(l) for i, l in batch]
        
        input_ids = nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.pad)
        labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

        attention_mask = (input_ids != self.pad).type(torch.long)
        return {
            'input_ids':input_ids,
            'attention_mask':attention_mask, 
            'labels':labels
            }

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        sample = self.dataset[index]['text']
        sample = self.tokenizer.encode(sample)[0:self.max_seq_len]
        
        input_ids = sample
        labels = [-100]*len(sample)
        for i in range(len(input_ids)):
            if random.random() <= 0.15:
                labels[i] = input_ids[i]
                rv = random.random()
                if rv <= 0.8:
                    input_ids[i] = self.mask
                elif rv <= 0.9:
                    input_ids[i] = random.randint(1, self.tokenizer.vocab_size)
        return input_ids, labels


class NSPData(Dataset):
    def __init__(self, dataset, tokenizer, max_seq_len):
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        self.cls = self.tokenizer.vocab_to_id[SpecialTokens.CLS.value.encode('utf-8')]
        self.pad = self.tokenizer.vocab_to_id[SpecialTokens.PAD.value.encode('utf-8')]
        self.sep = self.tokenizer.vocab_to_id[SpecialTokens.SEP.value.encode('utf-8')]

    def collate_fn(self, sample):
        input_ids = [torch.tensor(i) for i, l, ti in sample]
        labels = torch.tensor([l for i, l, ti in sample])
        token_type_ids = [torch.tensor(ti) for i, l, ti in sample]

        input_ids = nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.pad)
        token_type_ids = nn.utils.rnn.pad_sequence(token_type_ids, batch_first=True, padding_value=0)

        attention_mask = (input_ids != self.pad).type(torch.long)
        return {
            'input_ids':input_ids, 
            'attention_mask':attention_mask, 
            'labels':labels, 
            'token_type_ids':token_type_ids
            }

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        s1, s2 = self.dataset[index]
        s1 = self.tokenizer.encode(s1)
        s2 = self.tokenizer.encode(s2)
        
        rv = random.random()
        if rv > 0.5:
            rs1, rs2 = self.dataset[random.randint(0, len(self.dataset) - 1)]
            rs1 = self.tokenizer.encode(rs1)
            rs2 = self.tokenizer.encode(rs2)

            input_ids = [self.cls] + s1 + [self.sep] + rs2 + [self.sep]
            labels = 1
        else:
            input_ids = [self.cls] + s1 + [self.sep] + s2 + [self.sep]
            labels = 0
        
        token_type_ids = [0]*(len(s1) + 2) + [1]*(len(s2) + 1)
        return input_ids, labels, token_type_ids