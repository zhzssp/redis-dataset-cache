# serializer.py
import msgpack
import numpy as np
import torch

def serialize_batch(src_tensor: torch.Tensor, tgt_tensor: torch.Tensor) -> bytes:
    src = src_tensor.cpu().numpy()
    tgt = tgt_tensor.cpu().numpy()

    meta = {
        "src_shape": src.shape,
        "tgt_shape": tgt.shape,
        "src_dtype": str(src.dtype),
        "tgt_dtype": str(tgt.dtype)
    }

    # msgpack supports binary data --> pack meta + raw binaries as a map
    packed = msgpack.packb({
        "meta": meta,
        "src_bytes": src.tobytes(),
        "tgt_bytes": tgt.tobytes()
    }, use_bin_type=True)

    return packed

def deserialize_batch(packed: bytes, device=None):
    unpacked = msgpack.unpackb(packed, raw=False)
    meta = unpacked["meta"]
    src_bytes = unpacked["src_bytes"]
    tgt_bytes = unpacked["tgt_bytes"]

    src_arr = np.frombuffer(src_bytes, dtype=np.dtype(meta["src_dtype"])).reshape(meta["src_shape"])
    tgt_arr = np.frombuffer(tgt_bytes, dtype=np.dtype(meta["tgt_dtype"])).reshape(meta["tgt_shape"])

    src_tensor = torch.from_numpy(src_arr)
    tgt_tensor = torch.from_numpy(tgt_arr)
    if device is not None:
        src_tensor = src_tensor.to(device, non_blocking=True)
        tgt_tensor = tgt_tensor.to(device, non_blocking=True)
    return src_tensor, tgt_tensor
