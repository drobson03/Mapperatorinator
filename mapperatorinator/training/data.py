"""Training datasets, dataloaders and the cross-process training state."""
import heapq
import multiprocessing
import time
from multiprocessing.managers import Namespace

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, default_collate

from mapperatorinator.config import TrainConfig
from mapperatorinator.dataset.osu_parser import OsuParser
from mapperatorinator.tokenizer import Tokenizer




def get_shared_training_state() -> Namespace:
    mgr = multiprocessing.Manager()
    shared = mgr.Namespace()
    shared.current_train_step = 1
    shared.current_epoch = 1
    shared.last_log = time.time()
    shared.current_loss = np.inf
    shared.best_loss = np.inf
    return shared



def get_dataset(args: TrainConfig, **kwargs) -> IterableDataset:
    if args.data.dataset_type == "mmrs":
        from mapperatorinator.dataset.mmrs_dataset import MmrsDataset
        return MmrsDataset(args=args.data, **kwargs)
    elif args.data.dataset_type == "web":
        from mapperatorinator.dataset.web_dataset import WebDataset
        return WebDataset(args=args.data, **kwargs)
    else:
        raise NotImplementedError(f"Unknown dataset_type {args.data.dataset_type!r} (expected mmrs/web)")


def get_dataloaders(tokenizer: Tokenizer, args: TrainConfig, shared: Namespace) -> tuple[DataLoader, DataLoader]:
    parser = OsuParser(args, tokenizer)
    datasets = {
        "train": get_dataset(
            args=args,
            test=False,
            parser=parser,
            tokenizer=tokenizer,
            shared=shared,
        ),
        "test": get_dataset(
            args=args,
            test=True,
            parser=parser,
            tokenizer=tokenizer,
            shared=shared,
        ),
    }

    dataloaders = {}
    for split in ["train", "test"]:
        dataset = datasets[split]
        batch_size = args.optim.batch_size // args.optim.grad_acc
        num_indices = args.data.train_dataset_end - args.data.train_dataset_start if split == "train" else args.data.test_dataset_end - args.data.test_dataset_start
        if num_indices < args.dataloader.num_workers:
            print(f"Warning: Number of {split} samples ({num_indices}) is less than the number of dataloader workers ({args.dataloader.num_workers}). Reducing num_workers to {num_indices}.")
            num_workers = num_indices
        else:
            num_workers = args.dataloader.num_workers

        dataloader_kwargs = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=default_collate,
            pin_memory=args.dataloader.pin_memory,
            drop_last=args.dataloader.drop_last,
            persistent_workers=num_workers > 0,
            worker_init_fn=worker_init_fn if args.data.dataset_type == "mmrs" else None,
        )

        if args.dataloader.balancer_buffer_size > 0 and num_workers > 0:
            # Empty the whole balancer buffer into the prefetch buffer, so it starts filling the balancer buffer immediately while training
            dataloader_kwargs["prefetch_factor"] = int(args.dataloader.balancer_buffer_size / batch_size * args.dataloader.balancer_prefetch_factor)
            dataloader_kwargs["batch_size"] = None
            dataloader_kwargs["drop_last"] = None
            dataset = TokenBalancedBatcher(
                dataset,
                batch_size=batch_size,
                buffer_size=args.dataloader.balancer_buffer_size,
            )

        dataloaders[split] = DataLoader(dataset, **dataloader_kwargs)

    return dataloaders["train"], dataloaders["test"]


def worker_init_fn(worker_id: int) -> None:
    """
    Give each dataloader a unique slice of the full dataset.
    """
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset  # the dataset copy in this worker process
    overall_start = dataset.start
    overall_end = dataset.end
    # configure the dataset to only process the split workload
    per_worker = int(
        np.ceil((overall_end - overall_start) / float(worker_info.num_workers)),
    )
    dataset.start = overall_start + worker_id * per_worker
    dataset.end = min(dataset.start + per_worker, overall_end)


class TokenBalancedBatcher(torch.utils.data.IterableDataset):
    def __init__(self, source_dataset, batch_size=16, buffer_size=2048):
        assert buffer_size % batch_size == 0, "Buffer size must be an integer multiple of batch_size."
        self.source_dataset = source_dataset
        self.batch_size = batch_size
        self.buffer_size = buffer_size

    @property
    def start(self):
        return self.source_dataset.start

    @property
    def end(self):
        return self.source_dataset.end

    @start.setter
    def start(self, value):
        self.source_dataset.start = value

    @end.setter
    def end(self, value):
        self.source_dataset.end = value

    def __iter__(self):
        buffer = []

        for sample in self.source_dataset:
            length = sample["decoder_attention_mask"].sum()
            buffer.append((length, sample))

            if len(buffer) == self.buffer_size:
                yield from self._emit_batches(buffer)
                buffer = []

        if buffer:
            yield from self._emit_batches(buffer)

    def _emit_batches(self, buffer):


        batch_size = self.batch_size
        num_batches = len(buffer) // batch_size
        usable = num_batches * batch_size

        buffer = sorted(buffer[:usable], key=lambda x: x[0], reverse=True)

        batches = [[] for _ in range(num_batches)]
        totals = [0 for _ in range(num_batches)]

        heap = [(0, i) for i in range(num_batches)]
        heapq.heapify(heap)

        for length, sample in buffer:
            total, batch_idx = heapq.heappop(heap)

            batches[batch_idx].append(sample)
            totals[batch_idx] += length

            if len(batches[batch_idx]) < batch_size:
                heapq.heappush(heap, (totals[batch_idx], batch_idx))

        for batch in batches:
            if len(batch) == batch_size:
                yield batch
