# Recovery contract

Each new job starts at rest. Its root contains resolved.json, one attempt directory per invocation and immutable segment-NNNNN directories. Each 32-step segment ends just before the next regular N1 refactorization. The next step sees exactly the current velocity, previous **integration-step** velocity and current natural-datum pressure. The checkpoint is the union of field.npz, older.npz, observations.json and segment.json. At step 32 this is a current time of 40 ms and an older time of 38.75 ms. Replacing that older state with a returned frame invalidates BDF2.

The header binds the run SHA, parent header SHA, inclusive first/last steps, both times, both step sizes, diagnostics cursor, next BDF2 mode, mandatory refresh and hashes of all payloads. Consequently no in-memory factorization is needed. The prefix is sorted by step, never by modification time. Attach each disjoint version exactly once. Duplicate, conflicting, missing and stale histories fail before stepping. A partial notebook version is an ordinary prefix. **Only a contiguous 6,400-step chain with a verified final seal and both complete clocks is complete.**

| Status | Meaning |
|---|---|
| PREPARED | Identity written, attempt environment captured |
| RUNNING | Verified start step and parent recorded |
| CHECKPOINTED | New block verified, flushed and published |
| VERSION_COMPLETE | Attempt ended normally short of the horizon |
| COMPLETE | Final clock and tip verified |
| FAILED, BLOCKED, INVALID | Numerical or runtime exception, missing resources or incompatible state |

The header is written last inside a uniquely named hidden directory. Files are fsynced and the whole block is renamed on the same filesystem, followed by directory fsync. Interrupted hidden directories are ignored. A published but corrupt block stops verification. Restore its original bytes from another verified copy or start a clean continuation from the intact prefix, retaining suspect files for diagnosis. A process killed externally can leave a RUNNING attempt without an end receipt. The authenticated blocks determine recovery. Use one writer per root on local POSIX storage or the Linux filesystem inside WSL. WSL and a physical power loss have not been tested.

[Restart evidence](checkpoint_validation.json) compares the fresh F32 step 32 and a new process at step 64 to the original uninterrupted F32. Velocity, older velocity and pressure have zero maximum coefficient change. An actual production worker terminated with signal 15 after F32-H1 step 1,344. Its last published digest began 42c3fe59a759. The next process validated the prefix and continued to 1,376 without resetting the inlet or clock. An incomplete terminal timing receipt on that attempt is retained as a limitation. Tests separately check interrupted temporary files, competing branches, repeated blocks, incorrect mesh and timestep, modified bytes, and a split versus continuous solve. A checksum guards against accidental damage. It does not establish trusted authorship.

If the job dies before exporting a notebook version, only previously durable versions can be relied upon. A successful cloud save alone cannot pass the scientific gate. See the [guide](KAGGLE_EXECUTION_GUIDE.md).

Keep a 32-step cadence on these meshes. Median checkpoint times were 0.087 and 0.090 s, but F32-H1 step 6,048 took 23.91 s and R32-H1 step 6,176 took 16.73 s. The records do not isolate storage, memory or scheduling causes. Budget several extra minutes for final verification and packaging even on this machine. On shorter cloud sessions validate the budget with local-to-session measurements first.

## Loss of the last completion record

A follow-up review identified an interruption window after publishing step 6,400 and before publishing complete.json. The notebook had refused to resume at an already reached stop. The [public recovery layer](../../src/physgraph/foundation/recovery.py) now allows this exact case. It verifies every block, clock, initialization and terminal receipt, requires a unique consistent completion record for admission, and can re-create the missing seal with zero new integration steps. Attach the resulting seal-only version alongside every existing block version. An existing contradictory seal is a hard failure. A local directory lock excludes concurrent writers and abandoned pending control files are retained in hidden names. Published blocks and the source-bound N1 worker are unchanged.

[Rehearsal results](recovery_rehearsal.json) use temporary metadata views onto the actual completed jobs. The recovered SHA-256 for each seal matched the original exactly. Missing, duplicate and conflicting completion records were each rejected during scoring admission. A missing seal is recoverable only with the entire validated chain. Interrupted writer behavior on non-POSIX filesystems remains untested.
