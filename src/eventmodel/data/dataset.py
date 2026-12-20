"""Batches for training and evaluation, from a split's .npz.

A task longer than max_events is cut into consecutive windows; every row keeps its targets, so
nothing is lost. Windows of similar length are batched together to waste little on padding.
The batch order depends only on (seed, epoch), so a resumed run sees exactly the same batches.
"""
import numpy as np
import torch

TARGETS = ("y_next", "y_evid", "y_dt", "y_dt_cens", "y_done", "y_done_cens", "y_work", "y_work_cens")


class EventData:
    def __init__(self, path, max_events):
        z = np.load(path)
        self.a = {k: z[k] for k in z.files}
        o = self.a["offsets"]
        n = np.diff(o)
        k = (n + max_events - 1) // max_events                    # windows per task
        self.win_task = np.repeat(np.arange(len(n)), k)
        first = np.repeat(np.cumsum(k) - k, k)
        j = np.arange(len(self.win_task)) - first                 # window number inside its task
        self.win_start = o[self.win_task] + j * max_events
        self.win_len = np.minimum(max_events, o[self.win_task + 1] - self.win_start)
        self.n_rows = int(o[-1])
        self.n_tasks = len(n)

    def __len__(self):
        return len(self.win_start)

    def batches(self, batch_size, max_rows, seed=0, epoch=0, shuffle=True):
        """Lists of window ids. Each batch has at most batch_size windows and at most max_rows
        rows after padding."""
        if shuffle:
            rng = np.random.default_rng([seed, epoch])
            order = np.argsort(self.win_len + rng.random(len(self)), kind="stable")
        else:
            order = np.argsort(self.win_len, kind="stable")
        out, cur, cur_max = [], [], 0
        for w in order:
            m = max(cur_max, int(self.win_len[w]))
            if cur and (len(cur) >= batch_size or m * (len(cur) + 1) > max_rows):
                out.append(np.array(cur))
                cur, m = [], int(self.win_len[w])
            cur.append(w)
            cur_max = m
        if cur:
            out.append(np.array(cur))
        if shuffle:
            perm = np.random.default_rng([seed, epoch, 1]).permutation(len(out))
            out = [out[i] for i in perm]
        return out

    def collate(self, win_ids, device="cpu"):
        """Padded tensors for these windows, plus `rows`: the global row index of every
        position (-1 on padding), to put predictions back in place."""
        a = self.a
        B = len(win_ids)
        L = int(self.win_len[win_ids].max())
        rows = np.full((B, L), -1, dtype=np.int64)
        for i, w in enumerate(win_ids):
            s, n = self.win_start[w], self.win_len[w]
            rows[i, :n] = np.arange(s, s + n)
        mask = rows >= 0
        r = np.where(mask, rows, 0)
        batch = {
            "cat": torch.from_numpy(np.where(mask[..., None], a["cat"][r], 0).astype(np.int64)),
            "num": torch.from_numpy(np.where(mask[..., None], a["num"][r], 0.0).astype(np.float32)),
            "mask": torch.from_numpy(mask),
            "rows": torch.from_numpy(rows),
        }
        for k in TARGETS:
            if k not in a:       # datasets made before code 0.4.0 have no work targets
                continue
            v = a[k][r]
            if v.dtype == bool:
                batch[k] = torch.from_numpy(np.where(mask, v, False))
            else:
                batch[k] = torch.from_numpy(np.where(mask, v, -1).astype(np.int64))
        return {k: t.to(device) for k, t in batch.items()}
