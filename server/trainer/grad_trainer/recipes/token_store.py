"""Bound the SFT token cache independently of the size of the dataset."""
from __future__ import annotations

from array import array
import tempfile

import numpy as np


class TokenStore:
    """Small sets stay in memory. Spill once and index exact token/mask pairs for later epochs."""

    def __init__(self, limit=64 << 20):
        self.limit = limit
        self.memory = []
        self.file = None
        self.offsets = array("Q", [0])

    def close(self):
        if self.file is not None:
            self.file.close()

    def append(self, example):
        ids, mask = example
        # Also bound object overhead on datasets with many very short records.
        self.limit -= ids.nbytes + mask.nbytes + 320
        if self.file is None and self.limit < 0:
            self.file = tempfile.TemporaryFile()
            self.dtypes = (ids.dtype, mask.dtype)
            for pair in self.memory:
                self._write(*pair)
            self.memory.clear()
        if self.file is None:
            self.memory.append(example)
        else:
            self._write(ids, mask)

    def _write(self, ids, mask):
        if (ids.dtype, mask.dtype) != self.dtypes or ids.shape != mask.shape or ids.ndim != 1:
            raise ValueError("Inconsistent SFT token or mask encoding")
        self.file.write(ids.tobytes())
        self.file.write(mask.tobytes())
        self.offsets.append(self.file.tell())

    def __len__(self):
        return len(self.memory) if self.file is None else len(self.offsets) - 1

    def tokens(self, index):
        if self.file is None:
            return len(self.memory[index][0])
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return (self.offsets[index + 1] - self.offsets[index]) // sum(d.itemsize for d in self.dtypes)

    def __getitem__(self, index):
        if self.file is None:
            return self.memory[index]
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = self.offsets[index:index + 2]
        self.file.seek(start)
        size = end - start
        data = self.file.read(size)
        if len(data) != size:
            raise OSError("Incomplete temporary token cache")
        a, b = self.dtypes
        length = size // (a.itemsize + b.itemsize)
        return np.frombuffer(data, a, length).copy(), np.frombuffer(data, b, length, length * a.itemsize).copy()
