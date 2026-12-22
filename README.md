# three-rust

three.js's WebGPU renderer, ported to native Rust on
[webgpu-rust](https://github.com/polyforest/webgpu-rust). It covers what one project uses, not
all of three.js. Based on three.js r186 (MIT, see `LICENSE`).

| Crate         | What it holds                                                 |
| ------------- | ------------------------------------------------------------- |
| `three-tsl`   | The shading language: node graphs that compile to WGSL        |
| `three-core`  | Scene graph, cameras, geometry, lights                        |
| `three-renderer` | Materials, lighting, shadows and drawing                   |
| `three-gltf`    | glTF binaries: nodes, geometry, materials and packed pictures  |
| `three-ktx2`    | KTX2 pictures, unpacked into what the GPU at hand samples      |

Expects `webgpu-rust` checked out next to this repository.

They are separate so that a change to a shader or a scene rebuilds little.
