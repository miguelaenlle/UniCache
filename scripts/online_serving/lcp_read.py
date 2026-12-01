"""Reader for PrefixSim's `lcp` prefix-cache trace format (spec: cacheMon/PrefixSim doc/lcp_format.md).

Layout: 8192-byte header, then per request a 68-byte record followed by n_blocks 16-byte block
entries (block_id u64, next_access_delta i64). Block ids are prefix-unique: two entries share an
id only if the block and its whole prefix are identical.

Usage:
  python lcp_read.py meta  <trace.lcp.zst> <out.npz>
      Per-request table (arrival, completion, session, user, blocks, tokens, turn). No block ids.
  python lcp_read.py jsonl <trace.lcp.zst> <out.jsonl> <t0_s> <t1_s> [stride=1]
      Requests that arrive in [t0, t1), sorted by arrival, in the hash-id format the other
      screening scripts read: timestamp (ms, rebased to t0), input_length, output_length,
      hash_ids, session_id, turn, chat_id, parent_chat_id. stride=k keeps every k-th block id (position k-1, 2k-1, ...),
      which is still a valid prefix chain at k times the block size.
"""
import json, struct, sys
import numpy as np
import zstandard

HEADER, REC = 8192, struct.Struct("<qqqqqIIIiiii")   # 68 bytes
MAGIC = 0x6C63700000000001


def records(path):
    """Yield (record tuple, raw block bytes) for every request."""
    with open(path, "rb") as f:
        r = zstandard.ZstdDecompressor(max_window_size=1 << 31).stream_reader(f, read_size=1 << 22)
        head = r.read(HEADER)
        magic, version = struct.unpack_from("<QQ", head)
        if magic != MAGIC or version != 1:
            raise ValueError("not an lcp v1 file")
        stat = struct.unpack_from("<10q", head, 16)
        yield dict(zip(("stat_version", "n_req", "n_block", "n_unique_block", "n_session", "n_user",
                        "max_blocks_per_req", "first_complete_us", "last_complete_us", "block_size_tokens"), stat))
        while True:
            b = r.read(REC.size)
            if not b:
                return
            rec = REC.unpack(b)
            need, chunks = rec[7] * 16, []
            while need:
                c = r.read(need)
                if not c:
                    raise ValueError("truncated trace")
                chunks.append(c); need -= len(c)
            yield rec, b"".join(chunks)


def main():
    mode, path, out = sys.argv[1:4]
    it = records(path)
    stat = next(it)
    print(stat, file=sys.stderr)
    if mode == "meta":
        rows = np.empty((stat["n_req"], 8), dtype=np.int64)
        for i, (rec, _) in enumerate(it):
            rows[i] = (rec[0], rec[1], rec[5], rec[6], rec[7], rec[8], rec[9], rec[10])
        np.savez_compressed(out, rows=rows, block_size=stat["block_size_tokens"],
                            columns=["start_us", "complete_us", "session", "user", "n_blocks", "input", "output", "turn"])
        print(f"wrote {out}: {len(rows)} requests", file=sys.stderr)
    elif mode == "jsonl":
        t0, t1 = float(sys.argv[4]) * 1e6, float(sys.argv[5]) * 1e6
        stride = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        keep = []
        for rec, blocks in it:
            if t0 <= rec[0] < t1:
                ids = np.frombuffer(blocks, dtype="<u8")[0::2]
                keep.append((rec[0], rec[8], rec[9], ids[stride - 1::stride].tolist(), rec[5], rec[10], rec[2], rec[3]))
            elif rec[0] >= t1 and rec[0] - 6 * 3600e6 > t1:
                break                                   # completion-ordered: stop well past the window
        keep.sort(key=lambda x: x[0])
        with open(out, "w") as f:
            for start, inp, outp, ids, sess, turn, chat, parent in keep:
                f.write(json.dumps({"timestamp": round((start - t0) / 1000, 3), "input_length": inp,
                                    "output_length": outp, "hash_ids": ids, "session_id": sess, "turn": turn,
                                    "chat_id": chat, "parent_chat_id": parent}) + "\n")
        print(f"wrote {out}: {len(keep)} requests, block size {stat['block_size_tokens'] * stride} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
