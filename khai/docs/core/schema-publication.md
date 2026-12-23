# Schema Publication

Core publishes its engine and shared-file contracts. An image publishes its own versioned file
contracts in `gear/schemas.yaml`, generated from the owning repository's classes beside its
component declarations. `khai-op describe` carries that map under
`capabilities.gears.<declaration-name>.schemas`.

Names are public filename stems, such as `mining-result.v1`. The schema body retains its public
`$id`, descriptions, required fields and constraints. Schemas must have only document-local
references. Names cannot contain path separators or escape the output directory.

An export without image documents contains core schemas only:

```sh
python -m khai.core.cv schemas --out schemas/core
```

A host with no gear packages installed can export the described site's union:

```sh
python -m khai.core.cv schemas --out schemas/site \
  --describe pytorch-describe.json \
  --describe data-describe.json \
  --describe deploy-describe.json
```

The four relocated public schemas keep their names and contents:

- `image-mining-request.v1`: the model image.
- `gap-report.v1` and `mining-result.v1`: the data image.
- `engine-metadata.v1`: the deploy image.

Duplicate schema names across image declarations are refused, even with identical bodies. An
image cannot override a core schema. All described names and schemas are validated before the
exporter creates its output folder or writes a file.

`search-report.v1` is intentionally removed: its classes had no production reader or writer.
It is not replaced by an unimplemented report producer.
