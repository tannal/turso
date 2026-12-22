# Foreign key reads

## The problem

MVCC gives snapshot isolation. A transaction reads its snapshot, and COMMIT fails only
when another transaction wrote the same row. A foreign key check only reads. So two
`BEGIN CONCURRENT` transactions can each pass their checks and both commit:

- Transaction A deletes a parent row. Its snapshot has no child row of it.
- Transaction B inserts a child row of that parent row. Its snapshot has the parent row.

The child row then has no parent row. This is write skew, and it breaks the foreign key.

## The rule

A transaction records what its foreign key checks and foreign key actions read. COMMIT
checks these reads again. Transaction T has the begin timestamp `begin_ts` and gets the
commit timestamp `end_ts` when it becomes Preparing. T fails with
`LimboError::ReadWriteConflict` when another transaction changed the result of one of
these reads with a commit timestamp after `begin_ts` and before `end_ts`.

The transaction that becomes Preparing first wins. The other transaction of a pair sees
the write of the first one in its window, as committed or as Preparing, and fails. A
Preparing writer can still abort, so a read must hold for both outcomes.

Only a `BEGIN CONCURRENT` transaction records and checks (`ReadTracking::at_begin`). An
exclusive transaction is serial: it gets the exclusive lock only when no transaction
committed after its snapshot, and no concurrent transaction commits while it holds the
lock (`acquire_exclusive_tx`). A connection with foreign keys off runs no check, so it
records nothing.

## What a transaction records

`TxReadSet` in `core/mvcc/database/read_set.rs` has three kinds of reads.

| Read | Who records it | What COMMIT asks |
|------|----------------|------------------|
| Probed key | A probe for one key: the rowid of a parent row, or a prefix of a key of a parent UNIQUE index or of a child index (`FkRead::Probe`) | Does each key with this value exist at `end_ts` as it did at `begin_ts`? (`RangeCheck::Existence`) |
| Range | A walk of more than one key, such as a scan of a child table that COMMIT cannot check by key (`FkRead::Scan`) | Did a version in the range begin or end in the window? (`RangeCheck::Versions`) |
| Key scan | A scan of a child table without an index on the foreign key columns, for the child rows of one parent key (`Insn::FkKeyScan`) | Did another transaction add a row version that can have the key and that is still there? |

A cursor records nothing unless the translator marks it. `translate/fkeys.rs` marks the
cursors of the checks, and `ProgramBuilder::mark_fk_action_cursors` marks the cursors of
an action program. A scan that records a key scan has the mark `FkRead::KeyScan`: its
cursor records nothing, also when the scan is a check inside an action program.
`PRAGMA foreign_key_check` and the reads of a query are not marked.

The existence check makes two cases pass that a check of versions would fail:

- An update of other columns of a parent row makes a new version of the row. The key
  still exists, so a child insert of another transaction commits.
- Two transactions that insert child rows of the same parent row both commit.

A key scan decides a pair of values only when the comparison opcodes compare the pair
without a conversion: two integers, two numbers when the affinity is not TEXT, two texts
when the collation is BINARY and the affinity is not numeric, and two blobs. For each
other pair it answers that the values can be equal. The translator emits no key scan when
the comparison does not have the SQLite order of values, as with the comparison function
of a typed dialect, when the foreign key casts the child value, or when the child column
is a virtual generated column. The scan then records that it read the whole table.

## Limits of the read set

- A transaction keeps each probed key once. The probed keys grow with the rows that the
  transaction writes, and they have no limit: COMMIT looks up each of them.
- A transaction keeps at most `MAX_RANGES_PER_TABLE` ranges of one table or index, and at
  most that number of keys for the key scans of one table. Past the limit it records that
  it read the whole table.

## The check at COMMIT

`MvStore::check_read_ranges` runs after the check of write-write conflicts, while the
transaction is Preparing.

1. Each table and index has a commit stamp: the highest `end_ts` of a writer of it that
   became Preparing (`table_commit_stamps`). When the stamp is not after `begin_ts`, no
   transaction wrote the table in the window, and COMMIT skips its reads. This is the
   common case, and it costs one load of an atomic integer for each table that the
   transaction read.
2. For a probed key, COMMIT looks up the key in the row map or in the index map, and
   reads the version chain of each key with this value.
3. For a key scan, COMMIT walks the rows of the child table that are in memory, and
   compares each version that began in the window with the keys. So its time grows with
   the number of rows of the child table in memory.

The check reads only memory. While the transaction is Preparing, garbage collection keeps
each version that began or ended after `begin_ts`.

## False conflicts

COMMIT can fail when no child row would lose its parent row. Each of these is safe.

- A key scan cannot decide a pair of values, for example two texts with the NOCASE
  collation.
- A transaction passed a limit of the read set and records that it read the whole table.
- `INSERT OR REPLACE` replaces a parent row. The statement deletes the old row, so it
  reads the child rows of its key, also when the new row has the same key.
- A parent row gets another rowid and keeps a UNIQUE key. The entry of the UNIQUE index
  has the rowid, so the entry that a child probe read is gone.
- A statement failed, or `ROLLBACK TO` undid it. Its reads stay in the read set.
- Two writers in the window of a probed key are Preparing, or the state of a writer is
  not known.

## Tests

- `tests/integration/mvcc/foreign_key_reads.rs`: each case with and without indexes on
  the child keys, and a fuzz test that looks for child rows without a parent row.
- `tests/integration/mvcc/cost_scaling.rs` (`test_fk_*`): what a statement records, and
  how much work COMMIT does.
- `testing/stress/tests/shuttle_mvcc.rs`: the same transactions with random schedules of
  the threads.
- `testing/concurrent-simulator`: the `ForeignKeyWrite` workload and the
  `ChildRowsHaveParents` property.

## Possible next steps

These are not implemented.

- **SERIALIZABLE.** `ReadTracking` can get a mode in which each cursor records its reads,
  not only the cursors of foreign key checks. `check_read_ranges` then checks them in the
  same way.
- **Fail at the statement.** PostgreSQL fails the statement of a child insert when the
  parent row is already gone. Here the insert passes in its snapshot and the COMMIT fails.
  A probe can see at once that a committed transaction ended the parent row after
  `begin_ts`, and fail the statement then.
- **Reads of a savepoint.** `ROLLBACK TO` can remove the reads of the statements that it
  undoes.
- **Row claims.** `SELECT ... FOR UPDATE`, `NOWAIT` and `SKIP LOCKED` of the PostgreSQL
  frontend can be a write of the row with the same content. The row then is in the write
  set, and the write-write rule makes a second claim fail. No table of locks is
  necessary. A claim that waits needs a wait queue, which MVCC does not have.
