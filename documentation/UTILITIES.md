# Result snapshots

Return to [reproduction](README.md).

Live workers need independent trial files for resume, audits and failed-fit diagnostics.
Freeze writers first. Inventory the complete collection, preserve its original receipts
and make a tested independent backup. Create a separate version for each study, source
tier and collection. Do not select one tier as a complete report.

For a **closed** local collection, substitute an actual source directory, study ID and
version. The source must have the experiment groups directly under it. A historical
`output CreditPFN` directory is a valid explicit source. Do not run these commands while
a training, evaluation or submission process can change its inputs.

```sh
python -m src.utils.result_store publish "CLOSED_SOURCE" output/studies STUDY VERSION
python -m src.utils.result_store verify output/studies/STUDY/VERSION --source "CLOSED_SOURCE"
```

For one frozen release split between DATA and PROJECT, a single publisher can read
both closed directories directly. Use physical paths after checking mount aliases.
Confirm the two inventories belong to the same release before combining them.
Different generations, unfinished transfers and conflicting records stay separate.

```sh
python -m src.utils.result_store publish "DATA_OUTPUT" "STUDIES" STUDY VERSION --project "PROJECT_OUTPUT"
python -m src.utils.result_store verify "STUDIES/STUDY/VERSION" --source "DATA_OUTPUT" --project "PROJECT_OUTPUT"
```

Every entry retains its original tier. An overlapping name stops publication even when
both byte sequences match. Restoration produces a combined working copy in a new
directory. It never writes to the original mounts. A training audit or replay needs
its own working copy and matching checkpoint pairs. Route the output root and
staging root through the [path helpers](../src/utils/paths.py), keeping the input
and base checkpoint roots distinct. Never use a notebook as a launch controller.

Record the printed manifest SHA-256 outside the publication tree. Compare it with the
publisher's independently retained digest at the receiving site. Check the original
inventory and distinct attempts before accepting the transfer.

```sh
python -m src.utils.result_store verify output/studies/STUDY/VERSION --sha256 DIGEST
python -m src.utils.result_store restore output/studies/STUDY/VERSION FRESH_DIRECTORY --sha256 DIGEST
```

The [store](../src/utils/result_store.py) writes a ZIP64 partition for each experiment.
It preserves each original member, including incomplete and failed attempts, at its
group-relative location. An internal index records paths, sizes, digests and available
comparison keys. It does not replace the row-level fields or the raw receipts. Nested
prediction arrays, metric files, training steps, seeds, fold assignments, context sizes,
model scopes, preprocessing options and precision variants retain their original bytes.
Figures and reports are regenerated separately. An interrupted writer leaves an unselected
partial directory. Investigate it before retrying. Reuse an existing version only when
the source still matches exactly.

Only a complete, reconciled, local analysis collection may be selected.

```sh
python -m src.utils.result_store select output/studies/STUDY/VERSION --sha256 DIGEST
```

The selector refuses to overwrite an existing different version. The local report pointer
binds one manifest. Set `CREDITPFN_REPORT_SHA256` to that same digest in the report
process to reject a missing or changed selection. Report readers verify the index
and every member they consume. Missing
groups stay empty even when loose results exist. A selected report does not authorize
training, validate a new source revision or supply a restart checkpoint. Recovery requires
the matching original source, environment, training state and release-specific receipts.
Preserve frozen historical archives and unresolved variants independently.
