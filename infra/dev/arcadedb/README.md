# ArcadeDB development service

Start explicitly from the repository root:

```console
nix run path:./infra/dev/arcadedb
```

The dedicated flake pins ArcadeDB 26.11.1. It listens on `127.0.0.1:2480`,
stores state under ignored `.local/arcadedb/`, and creates a mode-0600 root
password file on first start. Stop with Ctrl-C. This does not install a system
service or change the default development shell.

The default JVM heap is `-Xms128m -Xmx2048m`. Override it explicitly if needed:

```console
ARCADEDB_OPTS_MEMORY='-Xms256m -Xmx4096m' nix run path:./infra/dev/arcadedb
```

Other overrides: `ARCADEDB_HTTP_PORT`, `ARCADEDB_DEV_STATE_DIR`,
`ARCADEDB_ROOT_PASSWORD_FILE`, and `ARCADEDB_SETTINGS`. Keep state inside this
repository. The separate shell also provides `connections-arcadedb`:

```console
nix develop path:./infra/dev/arcadedb
connections-arcadedb
```

Follow the [ingestion guide](../../../graph/README.md) to fetch sources, build
pools, populate the graph and verify it. The current database is `connections`;
Python commands use the repository's default Nix shell and uv.
