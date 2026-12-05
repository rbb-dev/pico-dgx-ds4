# fabric-xfer: the setup's copy over both rails

`deploy/setup.sh` uses fabric-xfer to copy each worker's files from rank 0 to that worker over RDMA on both fabric rails.
It is written in C against libibverbs, and nothing needs installing on a DGX Spark (gcc, make and libibverbs-dev come with
DGX OS 7.6). The setup stops, naming the cause, if it cannot be built or its `selftest` finds no rails.

## What it does

- **Reads each file once.** The sender reads 16 MiB chunks with `O_DIRECT` into a ring of memory registered with the NIC and
  RDMA-writes each chunk to every receiver that needs it, alternating between the two rails. For files that go to
  different receivers (each worker's own weight file), the sender reads chunk 0 of every file, then chunk 1, and so on, so
  every receiver's disk writes concurrently.
- **Flow control by credits.** A receiver writes each ring slot to disk on its own threads and returns the slot to the
  sender (a one-byte send carrying the slot number as immediate data) only after the data is on disk. The sender never
  writes into a slot it holds no credit for, so a slow disk slows only its own receiver.
- **Checks every chunk.** The sender computes a CRC-32C checksum of each chunk from the bytes it read, and each receiver
  computes one from the bytes that arrived in its ring (using the ARMv8 CRC32C instructions, which the tool checks against
  a table implementation before relying on them). The receiver renames `name.partial` into place, with the file's mode and
  modification time, only when every chunk's checksums match.
- **Sends only what is missing.** The sender skips a file that a receiver already holds at the sender's size.
  `--verify-existing` also compares the chunk checksums of such copies.
- **One run for every worker's share.** A line of the path list is either `PATH` (sent to every target) or
  `N[,N...]<TAB>PATH` (sent only to the listed targets, numbered from 1). A run uses one sender and one ring; two
  concurrent runs would each lock a ring in memory and compete for it.
- **Progress output.** Every `--progress-s` seconds (default 1), the sender prints the bytes written to the receivers' disks
  out of the total, the percent done, the rate, the time left, each receiver's share and the rate on each rail.

## Safety

- A receiver accepts one connection, only from the sender's addresses (`--allow`), and only after a challenge. The wrapper
  makes a one-time token and passes it to the receiver on ssh's stdin and to the sender on file descriptor 3, never on a
  command line. The receiver sends a random nonce, and the sender answers with an HMAC-SHA256 over the nonce.
- Every path must be relative and may not contain `.` or `..` segments or control characters. The receiver opens everything
  beneath its destination folder with `openat2` (`RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS`) and masks mode bits to `0777`, so
  no setuid, setgid or sticky bit can be set.
- The receiver checks the slot, chunk number and length of every write against its ring and the plan.
- The fabric carries the data unencrypted.

## Memory

The ring is at most 8 GiB and at most half of `MemAvailable`. It shrinks to at most a quarter of `MemAvailable` when a
container whose name looks like an engine is running (`dsv41`, `tensorfold` or `glm53`; `--engine-pattern` changes the
pattern) or when less than 16 GiB is available. `--ring-gib N` sets the ring size directly, up to 80 % of `MemAvailable`. A
few GiB already keep a disk busy for seconds, and a larger ring takes longer to pin and only lengthens the final wait for
the disks.

## Command line

```
fabric-xfer.sh [-n THREADS] [-p PORT] [-l LABEL] [-s] SSH_TARGETS ADDRESSES SRC_DIR DEST_DIR < paths
```

- `SSH_TARGETS`: the workers as ssh addresses them (their LAN addresses), comma separated, for example
  `user@192.0.2.2,user@192.0.2.3`.
- `ADDRESSES`: each worker's fabric addresses, rail A first, workers separated by `;`
  (fabric addresses: `10.255.0.2,10.255.1.2;10.255.0.3,10.255.1.3`).
- `paths`: one per line, relative to `SRC_DIR`, optionally routed as above; each lands at the same path under `DEST_DIR`
  (an absolute path, or one under a literal `$HOME/`).
- `-n`: disk threads on each side (default 8, range 1 to 99). `-p`: control port on each worker (default 5400, range 1024
  to 65535). `-s`: print the number of bytes that would be sent and stop. `FX_OPTS` passes options to the sender and the receivers (`--ring-gib`, `--chunk-mib`, `--no-direct`,
  `--readback`, `--verify-existing`, `--gid-index`, `--engine-pattern`, `--progress-s`), `FX_SEND_OPTS` to the sender only (`--manifest PATH`).

The wrapper pipes the binary to each worker over ssh, runs it there and removes it.

## Build and test

```
make            # the binary, on a Spark (libibverbs)
make test       # the core, engine and wrapper tests; no RDMA device needed
./fabric-xfer selftest --addr 10.255.0.1 --addr 10.255.1.1    # this Spark's rail A and rail B addresses: device, port,
                                                               # GID, CRC speed and memory
```

The transfer-engine tests run the real sender and receivers over an in-process wire and cover every tail size, more chunks
than slots, three receivers in different states (each needed chunk is read once), routed files, corruption in flight, a bad
disk write, hostile paths, symlinks in the destination, wrong tokens and hostile immediate values.

## Measured

On four DGX Sparks (one ConnectX-7 port each, two rails, a RoCE switch with priority flow control), with the LLM engine stopped:

| What | Data | Time |
|---|---|---|
| each worker's own 80 GB weight file, three concurrently from one run | 241 GB | 44.5 s (5.41 GB/s) |
| Engram's packed shards to all three workers | 405.5 GB read once, 1,216.5 GB written | 207 s (1.96 GB/s read, 5.88 GB/s written in all) |

The tool checked every chunk by CRC-32C on both ends. In these runs, `sha256sum` also checked every file by SHA-256 on both
ends, outside the tool.
