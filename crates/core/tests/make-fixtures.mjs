// Writes fixtures.json from three.js: node make-fixtures.mjs <path to three's build/three.module.js>
import { writeFileSync } from "node:fs"
import { pathToFileURL } from "node:url"
const T = await import(pathToFileURL(process.argv[2]).href)
const shape = (g) => ({
  position: [...g.attributes.position.array],
  normal: [...g.attributes.normal.array],
  uv: [...g.attributes.uv.array],
  index: [...g.index.array],
})
const geometries = {
  box: shape(new T.BoxGeometry(1, 2, 3, 2, 1, 3)),
  plane: shape(new T.PlaneGeometry(2, 3, 2, 2)),
  sphere: shape(new T.SphereGeometry(1.5, 8, 6)),
  cylinder: shape(new T.CylinderGeometry(0.5, 1, 2, 7, 2)),
  cone: shape(new T.ConeGeometry(1, 2, 6)),
  torus: shape(new T.TorusGeometry(1, 0.3, 5, 7)),
}
const parent = new T.Object3D()
parent.position.set(1, 2, 3)
parent.rotation.set(0.3, -0.7, 1.1)
parent.scale.set(2, 1, 0.5)
const child = new T.Object3D()
child.position.set(-4, 0.5, 2)
child.rotation.set(-1, 0.2, 0.4)
parent.add(child)
parent.updateMatrixWorld()
const camera = new T.PerspectiveCamera(50, 1.6, 0.1, 1000)
camera.coordinateSystem = T.WebGPUCoordinateSystem
camera.position.set(3, 4, 5)
camera.lookAt(0, 1, 0)
camera.updateProjectionMatrix()
camera.updateMatrixWorld()
const flat = new T.OrthographicCamera(-4, 3, 2, -1, 0.5, 50)
flat.coordinateSystem = T.WebGPUCoordinateSystem
flat.updateProjectionMatrix()
writeFileSync(
  new URL("fixtures.json", import.meta.url),
  JSON.stringify({
    geometries,
    child: child.matrixWorld.elements,
    projection: camera.projectionMatrix.elements,
    view: camera.matrixWorldInverse.elements,
    orthographic: flat.projectionMatrix.elements,
    color: new T.Color("#5d8fc4").toArray(),
  }),
)
