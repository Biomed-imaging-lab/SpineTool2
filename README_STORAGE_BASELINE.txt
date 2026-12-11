SpineTool2 storage baseline v5

Change from v4:
- S3 download reads the remote sync manifest and restores recorded mtime_ns.
- A newly downloaded unchanged workspace therefore does not need a full re-hash.
- download metrics expose manifest_found and restored_mtimes.

Expected:
download -> restored_mtimes == file count
immediate sync-up -> hashed_files == 0
one changed file -> hashed_files == 1
