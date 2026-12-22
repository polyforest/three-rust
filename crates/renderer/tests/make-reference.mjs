// Draws the scenes of draw.rs with three.js itself, into reference.png and room.png:
//   PLAYWRIGHT_MODULE=…/playwright/index.js node make-reference.mjs <path to node_modules/three/build>
import { createServer } from "node:http"
import { readFile, writeFile } from "node:fs/promises"
import { join, normalize } from "node:path"
const { chromium } = (await import(process.env.PLAYWRIGHT_MODULE || "playwright")).default
const build = process.argv[2]
const page = `<!doctype html><canvas id="c" width="512" height="512"></canvas>
<script type="importmap">{"imports":{"three/webgpu":"/three.webgpu.js","three":"/three.webgpu.js","three/tsl":"/three.tsl.js"}}</script>
<script type="module">
import * as T from "three/webgpu"
const r = new T.WebGPURenderer({ canvas: document.getElementById("c"), antialias: true })
r.setPixelRatio(1); r.setSize(512, 512, false)
r.toneMapping = T.ACESFilmicToneMapping; r.toneMappingExposure = 1.05
r.shadowMap.enabled = true; r.shadowMap.type = T.PCFShadowMap
await r.init()
if (!r.backend.isWebGPUBackend) throw new Error("no WebGPU")
const scene = new T.Scene()
const camera = new T.PerspectiveCamera(45, 1, 0.1, 200)
if (location.search === "?room") await room()
else outside()
function outside() {
const sun = new T.DirectionalLight("#fff0d6", 3.2)
sun.position.set(6, 10, 4); sun.castShadow = true
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.02; sun.shadow.radius = 2
Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 40 })
const lamp = new T.PointLight("#ff5020", 30, 6, 2); lamp.position.set(-2.6, 1.2, 1.8)
scene.add(sun, new T.HemisphereLight("#bcd3ea", "#7a5a3e", 0.9), lamp)
const standard = (color, roughness, metalness) => new T.MeshStandardMaterial({ color, roughness, metalness })
const solid = (g, m, x, y, z) => { const o = new T.Mesh(g, m); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; scene.add(o); return o }
const ground = solid(new T.PlaneGeometry(60, 60), standard("#c8b48c", 0.9, 0), 0, 0, 0)
ground.rotation.x = -Math.PI / 2; ground.castShadow = false
solid(new T.SphereGeometry(1, 48, 32), standard("#b03030", 0.25, 0), 0, 1, 0)
solid(new T.TorusGeometry(0.6, 0.25, 24, 48), standard("#d0a030", 0.35, 1), 2.4, 0.86, 0.6)
const posts = new T.InstancedMesh(new T.BoxGeometry(1, 1, 1), standard("#6080a0", 0.6, 0), 12)
posts.castShadow = posts.receiveShadow = true; posts.frustumCulled = false
for (let i = 0; i < 12; i++) {
  const h = 0.6 + i * 0.12
  posts.setMatrixAt(i, new T.Matrix4().compose(new T.Vector3(i * 0.9 - 5, h / 2, -3),
    new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 1, 0), i * 0.4), new T.Vector3(0.4, h, 0.4)))
}
scene.add(posts)
camera.position.set(0.5, 4, 9); camera.lookAt(0, 0.8, 0)
}
async function room() {
  const { RoomEnvironment } = await import("/jsm/environments/RoomEnvironment.js")
  const { reflector, screenUV } = await import("three/tsl")
  scene.environment = new T.PMREMGenerator(r).fromScene(new RoomEnvironment()).texture
  scene.environmentIntensity = 0.8
  camera.position.set(0.4, 2, 7); camera.lookAt(0, 0.7, 0)
  const checks = new Uint8Array(64 * 64 * 4).fill(255)
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++)
    checks.fill(((x >> 3) ^ (y >> 3)) & 1 ? 200 : 40, (y * 64 + x) * 4, (y * 64 + x) * 4 + 3)
  const map = new T.DataTexture(checks, 64, 64)
  map.magFilter = T.LinearFilter; map.minFilter = T.LinearMipmapLinearFilter
  map.wrapS = map.wrapT = T.RepeatWrapping; map.generateMipmaps = true; map.needsUpdate = true
  const ball = new T.SphereGeometry(0.8, 48, 32)
  const balls = [
    { color: "#ffffff", roughness: 0.05, metalness: 1 }, { color: "#e0a92a", roughness: 0.35, metalness: 1 },
    { color: "#5d8fc4", roughness: 0.7, metalness: 0 }, { color: "#c0c0c0", roughness: 0.5, metalness: 0.2, map, bumpMap: map, bumpScale: 0.5 },
  ]
  balls.forEach((m, i) => {
    const o = new T.Mesh(ball, new T.MeshStandardMaterial(m)); o.position.set(i * 1.75 - 2.6, 0.9, 0); scene.add(o)
  })
  const glass = reflector(); const floor = new T.MeshBasicNodeMaterial()
  floor.colorNode = glass.sample(screenUV.flipX()).rgb.mul(0.6).add(0.02)
  const mirror = new T.Mesh(new T.PlaneGeometry(14, 14), floor)
  mirror.rotation.x = -Math.PI / 2; mirror.add(glass.target); scene.add(mirror)
  const spark = new T.Sprite(new T.SpriteMaterial({ color: "#ff8020", transparent: true, depthWrite: false, blending: T.AdditiveBlending }))
  spark.position.set(0.9, 2.2, 0.5); spark.scale.set(1.2, 0.5, 1); scene.add(spark)
}
await r.compileAsync(scene, camera)
for (let i = 0; i < 5; i++) { r.render(scene, camera); await new Promise(requestAnimationFrame) }
r.render(scene, camera)
window.image = document.getElementById("c").toDataURL("image/png")
</script>`
const server = createServer(async (request, response) => {
  const path = normalize(new URL(request.url, "http://x").pathname)
  if (path === "/") return response.setHeader("content-type", "text/html").end(page)
  try {
    response.setHeader("content-type", "text/javascript").end(await readFile(path.startsWith("/jsm/") ? join(build, "../examples", path) : join(build, path)))
  } catch {
    response.writeHead(404).end()
  }
}).listen(0, "127.0.0.1")
await new Promise((done) => server.once("listening", done))
const browser = await chromium.launch({ channel: "chrome", args: ["--enable-unsafe-webgpu", "--use-angle=metal"] })
try {
  for (const [query, file] of [["", "reference.png"], ["?room", "room.png"]]) {
  const tab = await browser.newPage()
  tab.on("pageerror", (e) => console.error("page:", e.message))
  tab.on("console", (m) => m.type() === "error" && console.error("console:", m.text()))
  await tab.goto(`http://127.0.0.1:${server.address().port}/${query}`)
  await tab.waitForFunction(() => window.image, null, { timeout: 30000 })
  const data = await tab.evaluate(() => window.image)
  await writeFile(new URL(file, import.meta.url), Buffer.from(data.split(",")[1], "base64"))
  }
} finally {
  await browser.close()
  server.close()
}
