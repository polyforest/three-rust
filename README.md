# three-rust

three.js's WebGPU renderer, ported to native Rust on
[webgpu-rust](https://github.com/polyforest/webgpu-rust). It covers a part of three.js, not
all of it. Based on three.js r186 (MIT, see `LICENSE`).

| Crate         | What it holds                                                 |
| ------------- | ------------------------------------------------------------- |
| `three-tsl`   | The shading language: node graphs that compile to WGSL        |
| `three-core`  | Scene graph, cameras, geometry, lights                        |
| `three-renderer` | Materials, lighting, shadows and drawing                   |
| `three-gltf`    | glTF binaries: nodes, geometry, materials and packed pictures  |
| `three-ktx2`    | KTX2 pictures, unpacked into what the GPU at hand samples      |

They are separate so that a change to a shader or a scene rebuilds little.

## Using it

Released crates are on the [releases page](https://github.com/polyforest/three-rust/releases), and cargo gets
them from there by itself. Say once in `.cargo/config.toml` where their index is:

```toml
[registries.three-rust]
index = "sparse+https://polyforest.github.io/three-rust/"
```

and then in `Cargo.toml`:

```toml
[dependencies]
three-core = { version = "0.1", registry = "three-rust" }
three-renderer = { version = "0.1", registry = "three-rust" }
```

## Releasing

Raise `version` in `Cargo.toml`, also where `[workspace.dependencies]` ask for these crates, and commit it with
`Cargo.lock`. Once CI passes on `main`, push a tag with the version, such as `v0.2.0`. The
[release workflow](.github/workflows/release.yml) tests and packs the crates, and adds them to the index on the
`crates` branch.
