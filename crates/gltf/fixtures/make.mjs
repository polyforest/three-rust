// Writes the fixtures: node make.mjs <directory with meshoptimizer in its node_modules>
import { writeFileSync } from "node:fs"
import { createRequire } from "node:module"
import { resolve } from "node:path"

const { MeshoptEncoder } = createRequire(resolve(process.argv[2], "x.js"))("meshoptimizer")
await MeshoptEncoder.ready
let seed = 7
const random = (n) => (seed = (Math.imul(seed, 48271) >>> 0) % 2147483647) % n
const write = (name, data) => writeFileSync(new URL(name, import.meta.url), data)

// Some bytes stay, some creep and some jump, so that every width is used.
const count = 1000
const vertices = new Uint8Array(count * 12)
for (let i = 0; i < count; i++)
  for (let k = 0; k < 12; k++)
    vertices[i * 12 + k] = k < 3 ? 9 : k < 6 ? i >> k : k < 9 ? i * 3 + random(k * 2) : random(256)
write("vertices.bin", vertices)
write("vertices.packed", MeshoptEncoder.encodeGltfBuffer(vertices, count, 12, "ATTRIBUTES"))

// A grid, then triangles from anywhere, then the grid from its start again.
const grid = []
for (let y = 0; y < 14; y++)
  for (let x = 0; x < 14; x++) {
    const a = y * 15 + x
    grid.push(a, a + 1, a + 15, a + 15, a + 1, a + 16)
  }
// Pairs that share the first edge.
const pairs = Array.from({ length: 40 }, (_, i) => [0, 1, 2, 1, 0, 3].map((v) => 300 + i * 4 + v)).flat()
const wild = Array.from({ length: 600 }, () => random(70000))
const triangles = new Uint8Array(new Uint32Array([...grid, ...pairs, ...wild, ...grid]).buffer)
write("triangles.packed", MeshoptEncoder.encodeGltfBuffer(triangles, triangles.length / 4, 4, "TRIANGLES"))
// The codec may turn a triangle's corners round, so keep what the original reads back.
const { MeshoptDecoder } = createRequire(resolve(process.argv[2], "x.js"))("meshoptimizer")
await MeshoptDecoder.ready
const back = new Uint8Array(triangles.length)
const packed = MeshoptEncoder.encodeGltfBuffer(triangles, triangles.length / 4, 4, "TRIANGLES")
MeshoptDecoder.decodeGltfBuffer(back, triangles.length / 4, 4, packed, "TRIANGLES")
write("triangles.bin", back)

// What the filters leave behind: 400 values of eight bytes (or 800 of four), packed and then unpacked, of each kind.
const some = (n) => Array.from({ length: n }, () => random(20001) / 10000 - 1)
const unit = (own) => own.map((v) => v / Math.hypot(...own))
const each = (n, make) => new Float32Array(Array.from({ length: n }, make).flat())
const filtered = [
  ["QUATERNION", 8, MeshoptEncoder.encodeFilterQuat(each(400, () => unit(some(4))), 400, 8, 14)],
  ["OCTAHEDRAL", 8, MeshoptEncoder.encodeFilterOct(each(400, () => [...unit(some(3)), 0]), 400, 8, 14)],
  ["EXPONENTIAL", 4, MeshoptEncoder.encodeFilterExp(each(800, () => some(1)), 800, 4, 15)],
  ["OCTAHEDRAL", 4, MeshoptEncoder.encodeFilterOct(each(800, () => [...unit(some(3)), 0]), 800, 4, 8)],
]
const parts = filtered.flatMap(([filter, stride, data]) => {
  const count = data.length / stride
  const back = new Uint8Array(data.length)
  const packed = MeshoptEncoder.encodeGltfBuffer(data, count, stride, "ATTRIBUTES", 0)
  MeshoptDecoder.decodeGltfBuffer(back, count, stride, packed, "ATTRIBUTES", filter)
  return [data, back]
})
write("filtered.bin", Buffer.concat(parts))
