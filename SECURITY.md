# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub's private vulnerability reporting: on the repository, open the **Security** tab and choose **Report a vulnerability**. Include the version or commit, the command you ran, and the file that triggers the problem if you can share it.

## What is in scope

- **Shard files.** The shard reader parses untrusted bytes. A malformed shard must be rejected with an error, never cause memory unsafety or a crash. The reader is fuzzed (`crates/tpt-llm-shard/fuzz`) and has mutation tests.
- **Checkpoints and manifests.** Both are read from disk and validated. A checkpoint with a bad checksum is refused, and a manifest that is not the expected schema is refused.
- **Checksums are for corruption, not for security.** The shard and checkpoint checksums are FNV-1a. They detect accidental corruption. They do not stop someone who edits a file on purpose. Treat a checkpoint or shard from an untrusted source as untrusted data.
- **Unsafe code.** The workspace forbids `unsafe` except for the memory map in `tpt-llm-shard`, which is the single `unsafe` block and is documented where it is.

## Response

We aim to acknowledge a report within seven days and to agree a fix and disclosure date with the reporter.
