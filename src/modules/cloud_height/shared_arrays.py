"""Numpy arrays that worker processes can use without copying, on any OS.

The cloud-height workers each build their own columns, so each needs the whole
scene: band rasters, cloud mask and detector footprints. On Linux before Python
3.14 the workers are forked, and simply inherit that data through copy-on-write.
Everywhere else -- spawn on Windows and macOS, forkserver on Linux from Python
3.14 -- a worker's arguments are pickled, which would send every worker its own
copy of the scene.

A ``SharedArray`` keeps its data in a named shared-memory block and pickles as
the block's name, shape and dtype: a worker attaches to the same physical memory
whatever the start method, so the scene exists once however many workers run.
"""
import os
import secrets
from multiprocessing import shared_memory

import numpy as np


class SharedArray:
    """A numpy array stored in a named shared-memory block.

    The process that creates it owns the block and must call ``release()`` when
    done, which frees the memory once every process has let go of it. A process
    that attaches (by unpickling) should call ``release()`` too; it only drops
    its own handle.

    Attributes:
        array: The data, a plain ``np.ndarray`` view of the block.
    """

    def __init__(self, shape, dtype, name=None):
        self.shape = tuple(int(n) for n in shape)
        self.dtype = np.dtype(dtype)
        if name is None:
            nbytes = max(int(np.prod(self.shape)) * self.dtype.itemsize, 1)
            # A recognisable prefix makes any leaked block (e.g. after the whole
            # job is killed) easy to find in /dev/shm.
            name = f"cth_{os.getpid()}_{secrets.token_hex(4)}"
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
            self._owner_pid = os.getpid()
        else:
            self._shm = shared_memory.SharedMemory(name=name)
            self._owner_pid = None
        self.array = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)

    @classmethod
    def copy_of(cls, values, dtype=None):
        """A new block holding ``values``, cast to ``dtype`` if given.

        The cast is written straight into the block, so no intermediate copy is
        made.
        """
        values = np.asarray(values)
        out = cls(values.shape, values.dtype if dtype is None else dtype)
        out.array[...] = values
        return out

    @property
    def name(self):
        return self._shm.name

    def __reduce__(self):
        # Pickle the address of the data, never the data itself.
        return (SharedArray, (self.shape, self.dtype.str, self.name))

    def release(self):
        """Drop this process's handle; the owner also frees the block.

        Safe to call more than once. A forked child holds a copy of its parent's
        object, so ownership is checked by process id, not by a flag: only the
        process that created the block unlinks it.
        """
        if self._shm is None:
            return
        self.array = None
        try:
            self._shm.close()
        except BufferError:
            # Another view of the block (e.g. inside an interpolator) is still
            # alive; the mapping goes when that view is garbage-collected.
            pass
        if self._owner_pid == os.getpid():
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
        self._shm = None
