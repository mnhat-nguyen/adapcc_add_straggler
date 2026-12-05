import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer


# ── Single-sentence datasets ──────────────────────────────────────────────────

class TokenizedDataset(Dataset):
    """Single-sentence dataset (IMDB, SST-2)."""

    def __init__(self, hf_dataset, tokenizer, text_field, label_field, max_length):
        self.data        = hf_dataset
        self.tokenizer   = tokenizer
        self.text_field  = text_field
        self.label_field = label_field
        self.max_length  = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item   = self.data[idx]
        enc    = self.tokenizer(
            item[self.text_field],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        inputs = {k: v.squeeze(0) for k, v in enc.items()}
        label  = torch.tensor(item[self.label_field], dtype=torch.long)
        return inputs, label


class PairDataset(Dataset):
    """Sentence-pair dataset (MNLI: premise + hypothesis)."""

    def __init__(self, hf_dataset, tokenizer, max_length):
        self.data       = hf_dataset
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc  = self.tokenizer(
            item['premise'], item['hypothesis'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        inputs = {k: v.squeeze(0) for k, v in enc.items()}
        label  = torch.tensor(item['label'], dtype=torch.long)
        return inputs, label


# ── SQuAD datasets ────────────────────────────────────────────────────────────

class SQuADTrainDataset(Dataset):
    """Yields (input_dict_with_positions, start_positions) for training."""

    def __init__(self, hf_dataset, tokenizer, max_length):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.features   = self._build(hf_dataset)

    def _build(self, ds):
        feats = []
        for ex in ds:
            enc     = self.tokenizer(
                ex['question'], ex['context'],
                max_length=self.max_length,
                padding='max_length',
                truncation='only_second',
                return_offsets_mapping=True,
            )
            seq_ids = enc.sequence_ids(0)
            offsets = enc['offset_mapping']

            start_pos = end_pos = 0
            answers   = ex['answers']
            if answers['text']:
                char_s = answers['answer_start'][0]
                char_e = char_s + len(answers['text'][0])
                for idx, (s, e) in enumerate(offsets):
                    if seq_ids[idx] != 1:
                        continue
                    if s <= char_s < e:
                        start_pos = idx
                    if s < char_e <= e:
                        end_pos = idx

            feats.append({
                'input_ids':       torch.tensor(enc['input_ids'],      dtype=torch.long),
                'attention_mask':  torch.tensor(enc['attention_mask'], dtype=torch.long),
                'token_type_ids':  torch.tensor(
                    enc.get('token_type_ids', [0] * self.max_length), dtype=torch.long),
                'start_positions': torch.tensor(start_pos, dtype=torch.long),
                'end_positions':   torch.tensor(end_pos,   dtype=torch.long),
            })
        return feats

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        f = self.features[idx]
        return (
            {k: f[k] for k in ('input_ids', 'attention_mask', 'token_type_ids',
                                'start_positions', 'end_positions')},
            f['start_positions'],   # target for start-position accuracy proxy
        )


class SQuADValDataset(Dataset):
    """Yields (input_dict, meta_dict) for EM evaluation."""

    def __init__(self, hf_dataset, tokenizer, max_length):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.features   = self._build(hf_dataset)

    def _build(self, ds):
        feats = []
        for ex in ds:
            enc = self.tokenizer(
                ex['question'], ex['context'],
                max_length=self.max_length,
                padding='max_length',
                truncation='only_second',
                return_offsets_mapping=True,
            )
            feats.append({
                'input_ids':      torch.tensor(enc['input_ids'],      dtype=torch.long),
                'attention_mask': torch.tensor(enc['attention_mask'], dtype=torch.long),
                'token_type_ids': torch.tensor(
                    enc.get('token_type_ids', [0] * self.max_length), dtype=torch.long),
                'offset_mapping': torch.tensor(enc['offset_mapping'], dtype=torch.long),
                'gold_answers':   ex['answers']['text'],
                'context':        ex['context'],
            })
        return feats

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        f = self.features[idx]
        return (
            {k: f[k] for k in ('input_ids', 'attention_mask', 'token_type_ids')},
            {'offset_mapping': f['offset_mapping'],
             'gold_answers':   f['gold_answers'],
             'context':        f['context']},
        )


def _squad_val_collate(batch):
    inputs_list, meta_list = zip(*batch)
    keys   = ('input_ids', 'attention_mask', 'token_type_ids')
    inputs = {k: torch.stack([b[k] for b in inputs_list]) for k in keys}
    meta   = {
        'offset_mapping': torch.stack([m['offset_mapping'] for m in meta_list]),
        'gold_answers':   [m['gold_answers'] for m in meta_list],
        'context':        [m['context']      for m in meta_list],
    }
    return inputs, meta


# ── Loader builder ────────────────────────────────────────────────────────────

def _make_loader(dataset, config, rank, world_size, shuffle, collate_fn=None):
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        if world_size > 1 else None
    )
    kw = dict(
        batch_size=config.batch_size,
        sampler=sampler,
        shuffle=(sampler is None and shuffle),
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=(config.num_workers > 0),
    )
    if collate_fn is not None:
        kw['collate_fn'] = collate_fn
    return DataLoader(dataset, **kw)


def _load_raw(hf_name, hf_subname, config, rank, world_size):
    from datasets import load_dataset
    if world_size > 1:
        if rank == 0:
            load_dataset(hf_name, hf_subname, cache_dir=config.data_root)
        dist.barrier()
    if hf_subname:
        return load_dataset(hf_name, hf_subname, cache_dir=config.data_root)
    return load_dataset(hf_name, cache_dir=config.data_root)


# ── Public entry point ────────────────────────────────────────────────────────

def get_text_dataloaders(config, rank: int, world_size: int):
    """Return (train_loader, val_loaders_dict)."""
    tokenizer  = AutoTokenizer.from_pretrained(
        getattr(config, 'tokenizer_name', config.model_name)
    )
    max_length = getattr(config, 'max_seq_length', 128)
    dataset    = config.dataset

    # ── SQuAD 1.1 ────────────────────────────────────────────────────────────
    if dataset == 'squad':
        raw = _load_raw('squad', None, config, rank, world_size)
        train_ds = SQuADTrainDataset(raw['train'],      tokenizer, max_length)
        val_ds   = SQuADValDataset(  raw['validation'], tokenizer, max_length)
        return (
            _make_loader(train_ds, config, rank, world_size, shuffle=True),
            {'val': _make_loader(val_ds, config, rank, world_size,
                                 shuffle=False, collate_fn=_squad_val_collate)},
        )

    # ── MNLI ─────────────────────────────────────────────────────────────────
    if dataset == 'mnli':
        raw      = _load_raw('glue', 'mnli', config, rank, world_size)
        train_ds = PairDataset(raw['train'],                 tokenizer, max_length)
        val_m_ds = PairDataset(raw['validation_matched'],    tokenizer, max_length)
        val_u_ds = PairDataset(raw['validation_mismatched'], tokenizer, max_length)
        return (
            _make_loader(train_ds, config, rank, world_size, shuffle=True),
            {'matched':    _make_loader(val_m_ds, config, rank, world_size, shuffle=False),
             'mismatched': _make_loader(val_u_ds, config, rank, world_size, shuffle=False)},
        )

    # ── IMDB ─────────────────────────────────────────────────────────────────
    if dataset == 'imdb':
        raw      = _load_raw('imdb', None, config, rank, world_size)
        train_ds = TokenizedDataset(raw['train'], tokenizer, 'text', 'label', max_length)
        test_ds  = TokenizedDataset(raw['test'],  tokenizer, 'text', 'label', max_length)
        return (
            _make_loader(train_ds, config, rank, world_size, shuffle=True),
            {'test': _make_loader(test_ds, config, rank, world_size, shuffle=False)},
        )

    # ── SST-2 ────────────────────────────────────────────────────────────────
    if dataset == 'sst2':
        raw      = _load_raw('glue', 'sst2', config, rank, world_size)
        train_ds = TokenizedDataset(raw['train'],      tokenizer, 'sentence', 'label', max_length)
        val_ds   = TokenizedDataset(raw['validation'], tokenizer, 'sentence', 'label', max_length)
        return (
            _make_loader(train_ds, config, rank, world_size, shuffle=True),
            {'test': _make_loader(val_ds, config, rank, world_size, shuffle=False)},
        )

    raise ValueError(f"Unknown text dataset '{dataset}'.")
