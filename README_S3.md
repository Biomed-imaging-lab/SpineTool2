# S3-compatible project storage

**Developer:** Yana Dmitrienko (DmitrienkoYana)  
**Version:** 0.1.0 (experimental)  
**Development period:** November–December 2026  
**Status:** Preliminary testing

Developed as part of a bachelor's thesis at Peter the Great St. Petersburg Polytechnic University. This contribution extends the existing SpineTool2 project; the original project authors and license notices are retained. Modified version: December 2026. See `licenses/LICENSE (spinetool)` (GNU GPL v3).

## Overview

The storage layer connects S3-compatible object storage to a local SpineTool2 workspace without changing the segmentation algorithms. Computation and project editing remain local. Synchronization is manually initiated, at file granularity, and runs in a Qt worker thread when launched from the GUI.

- Upload a saved project folder or the currently open saved project.
- Discover projects by their synchronization manifests and download them to empty local directories.
- Browse and download raw TIFF images from a separate namespace.
- Reuse SHA-256 digests when file size and modification time match the previous manifest.
- Compare local, common-base and remote manifests before uploading changes.
- Resolve supported file conflicts using an explicit local/cloud/both decision and retain backups.
- Display transfer progress and operation status; collect scan and transfer metrics.

## 1. Installation

Use the existing SpineTool2 installation procedure in `README.md`. Install the following packages into the **same Python environment used to run SpineTool2** if they are not already installed:

```sh
python -m pip install boto3==1.44.6 python-dotenv==1.2.4
```

They are also listed in `pip_requirements.txt`. For installations using the bundled Python environment, run the equivalent command with that environment's interpreter (on Windows, `external\python-env\python.exe` if present). Do not install a separate PyTorch or CUDA stack solely for the storage feature.

## 2. Configure S3

Create a machine-local `.env` in the repository root using `.env.s3.example.txt` as an example. Do not overwrite an existing configuration. Never commit actual credentials or upload `.env` as project data. The GUI reads this file through `python-dotenv`; existing environment variables take precedence. Boto3 resolves credentials through its standard credential chain (environment variables or an appropriate AWS profile).

| Variable | Purpose |
|---|---|
| `SPINETOOL_S3_ENDPOINT` | S3 endpoint URL; GUI permits HTTP only on loopback and requires HTTPS for remote hosts |
| `SPINETOOL_S3_BUCKET` | Existing accessible bucket |
| `SPINETOOL_S3_PREFIX` | Project namespace (default `projects`) |
| `SPINETOOL_S3_IMAGES_PREFIX` | Raw TIFF namespace (default `images`); must not overlap projects |
| `AWS_DEFAULT_REGION` | Region (default `us-east-1`) |
| `AWS_ACCESS_KEY_ID` | Access key, when using environment credentials |
| `AWS_SECRET_ACCESS_KEY` | Secret key, when using environment credentials |

Use a dedicated test bucket or isolated test prefixes and least-privilege credentials. For project operations, access is needed to list the appropriate keys, read and write objects/manifests, and read/write the conflict backup namespace when choosing the local version. Raw TIFF browsing/download requires list/read permissions. CLI `check` uses HeadBucket. Do not grant DeleteObject merely to use the GUI. Bucket creation is not performed by SpineTool2.

### Local smoke test with Moto (optional)

Use a separate terminal and a local Python environment for the mock S3 server:

```sh
python -m pip install "moto[server]"
moto_server -H 127.0.0.1 -p 5000
```

In the repository's Python environment, create a fresh test bucket (only on the loopback mock endpoint):

```sh
python -c "import boto3; c=boto3.client('s3',endpoint_url='http://127.0.0.1:5000',region_name='us-east-1',aws_access_key_id='local-test',aws_secret_access_key='local-test'); c.create_bucket(Bucket='spinetool-local')"
```

Example `.env` for this local mock only:

```dotenv
SPINETOOL_S3_ENDPOINT=http://127.0.0.1:5000
SPINETOOL_S3_BUCKET=spinetool-local
SPINETOOL_S3_PREFIX=projects
SPINETOOL_S3_IMAGES_PREFIX=images
AWS_DEFAULT_REGION=us-east-1
AWS_ACCESS_KEY_ID=local-test
AWS_SECRET_ACCESS_KEY=local-test
```

For an existing RustFS installation, use its configured S3 API endpoint and dedicated test bucket instead. Do not use a web console port as the API endpoint. The sample credentials above are for local testing only.

## 3. GUI workflow

Start SpineTool2 using the existing `python start.py` procedure. Alternatively, run `python scripts/s3_gui_preview.py` for a standalone storage-menu demo without the full project-analysis application.

The current S3 menu is in Russian:

| Menu action | Behavior |
|---|---|
| Синхронизировать папку в S3… | Select a local project folder and an S3 project name; confirm upload/sync |
| Отправить текущий сохранённый проект в S3… | Sync the folder containing the current `project_description.json` after confirmation |
| Скачать и открыть проект из S3… | List project manifests, select a project, download into an empty directory, optionally open it |
| Скачать исходный TIFF из S3… | List TIFF/TIFF objects in the image namespace, download to a new local TIFF filename |

Before any sync, save the project, finish processing, and stop editing files. Select only a dedicated project folder containing approved test data. Do not select the repository root, home directory, or a directory with secrets, symbolic links, junctions or unrelated files. Use one writer at a time, and use a stable unique cloud project name per workspace. Keep backups outside the synchronized folder.

Example acceptance scenario:

1. Create a disposable local project with a valid project description and sample image.
2. Upload it to a new test project prefix. Confirm success and transferred-file count.
3. Repeat sync without changing data. Expect zero project files uploaded and zero rehashed files if timestamps are preserved; the manifest may still be written.
4. Change one ordinary test file, save it, and sync. Expect only that file to be uploaded.
5. Download into a new empty local directory. Confirm SHA-256 verification and open the downloaded project. Do not edit the original and downloaded copies simultaneously.
6. Test divergent edits sequentially on two disposable copies. Confirm that a conflict blocks the normal upload. Resolve only after inspecting the chosen versions and backup locations.

For raw TIFF testing, place an authorized test image under `images/` using the test storage's existing client or console. The GUI lists `.tif` and `.tiff` files, downloads the selected revision, verifies the size, and verifies SHA-256 if object metadata includes `sha256`. A digest is computed even if remote SHA-256 is absent, but that is not an independent integrity check. ETag is not treated as a SHA-256 digest. The destination must not already exist. After download, create a project using the existing File menu and select the TIFF.

## 4. Data layout and synchronization

```text
s3://<bucket>/
  projects/<project-name>/
    project_description.json
    ... project files and subdirectories ...
    .spinetool-sync-manifest.json
  images/
    ... raw TIFF files ...
  __spinetool-conflict-backups__/
    ... remote conflict backups ...
```

The manifest (version 2) records relative paths, file sizes, modification times and SHA-256 digests. A local copy records the last acknowledged cloud state. The incremental scan reuses a previous digest when size and mtime_ns match. Download restores recorded modification times when possible. The first sync of a new workspace must use a new empty prefix, or adopt an existing manifest only when file contents agree.

Normal sync blocks when it detects conflicting changes or remote-only changes relative to the common base. Remote deletion is disabled in the GUI. Locally deleted files can remain in S3. In supported conflicts with existing local and remote files, choosing cloud backs up the local copy and installs the verified cloud file; choosing both keeps a local copy outside the workspace and installs the cloud version; choosing local backs up the remote object and manifest before replacing the remote file. Only the selected conflict is acknowledged; repeat sync to inspect remaining conflicts. Local backups are under `.spinetool-s3-backups` next to the workspace, not inside the project.

## 5. Automated checks and developer tools

From the repository root in the application environment:

```sh
python scripts/s3_resolution_selftest.py
python scripts/s3_browser_selftest.py
python scripts/s3_images_selftest.py
python scripts/s3_publication_selftest.py
```

These are offline regression tests with fake S3 clients: three conflict-resolution scenarios, six project-list/download checks and eight TIFF-related checks. The publication self-test additionally checks manifest privacy, configuration-file refusal, link refusal where supported, and explicit upload-path validation. They do not require actual credentials or a running S3 server.

Additional tools:

| File | Role |
|---|---|
| `utils/s3_storage.py` | S3 transfer, manifest comparison and conflict handling |
| `utils/s3_config.py` | GUI connection configuration |
| `utils/s3_images.py` | TIFF namespace and verified download |
| `utils/local_object_storage.py` | Filesystem baseline (not a network benchmark) |
| `application/widgets/qt_s3_sync.py` | GUI controller and worker jobs |
| `scripts/s3_baseline.py` | Storage and manifest CLI |
| `scripts/s3_conflict_guard.py` | Diagnostic common-base comparison |
| `scripts/s3_transfer_benchmark.py` | Separate S3 API and disk transfer timing |

For CLI options, use `python scripts/s3_baseline.py --help` and `python scripts/s3_baseline.py sync-up --help`. Unlike the GUI, the CLI does not automatically load the repository `.env`; set credentials/region in the shell or use a boto3 profile, and supply the endpoint explicitly. The following Windows CMD example is for the local mock server only. Use an existing disposable directory `test-project` and a previously unused cloud prefix:

```cmd
set AWS_ACCESS_KEY_ID=local-test
set AWS_SECRET_ACCESS_KEY=local-test
set AWS_DEFAULT_REGION=us-east-1
python scripts/s3_baseline.py check s3://spinetool-local --endpoint http://127.0.0.1:5000
python scripts/s3_baseline.py sync-up test-project s3://spinetool-local/projects/cli-test --endpoint http://127.0.0.1:5000
python scripts/s3_baseline.py download test-project-copy s3://spinetool-local/projects/cli-test --endpoint http://127.0.0.1:5000
```

The raw `upload` command does not establish a common-base manifest and is not recommended for synchronized projects. `--delete-remote` is an explicit CLI-only destructive option; do not use it in the preliminary test. Use isolated prefixes and folders for the benchmark as it writes probe files and objects. API timings include service and client overhead; loopback and filesystem results are not measurements of internet bandwidth.

## 6. Testing status and known limitations

- Offline regression scripts pass. Prior development testing used local Moto and RustFS; production laboratory storage and other users' full application installations still require acceptance tests.
- Synchronization is manual, not a background service or a distributed filesystem. Transfers are at file level; there is no block-level delta transfer.
- No distributed lock, conditional manifest commit or atomic multi-object transaction. Do not synchronize simultaneous writers. Network failures may leave a partially updated prefix or partially downloaded directory. Inspect the error and recover from backups; do not treat every failure as rollback. Use a fresh empty download folder on retry.
- The metadata-first scan can miss edits that preserve both file size and modification time. It is not a full rehash every time. Out-of-band changes to S3 objects without corresponding manifest updates are not reliably detected by ordinary sync.
- New S3 manifests omit the absolute workspace root; local manifests and diagnostic output may still include local paths. Existing remote manifests and backups can retain earlier paths. Project scans refuse `.env` / `.env.*` names and symbolic links or Windows reparse points outside the existing excluded internal directories. This is not a general secret scanner or protection against concurrent filesystem changes. Use only approved disposable data and do not select folders containing other credentials, unrelated files or links to external data.
- GUI project opening depends on `project_description.json` and existing SpineTool2 project handling. Storage preserves relative file paths but does not migrate arbitrary project schemas or rewrite absolute references embedded in project files. Changes to the project schema require compatibility tests and, where necessary, a project-specific adapter.
- Raw TIFF download uses a temporary file and hard-link publication; the destination filesystem must support hard links. TIFF decoding and scientific validity are outside the transfer integrity checks.
- No production deployment, real-site bandwidth result, model registry, or ClearML integration is claimed for this release.

Report issues in the associated pull request with the operating system, application version, operation, steps to reproduce and sanitized error output. Do not attach credentials, protected datasets or private endpoint details.
