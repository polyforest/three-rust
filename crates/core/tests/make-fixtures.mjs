// Writes fixtures.json from three.js: node make-fixtures.mjs <path to three's build/three.module.js>
import { writeFileSync } from "node:fs"
import { pathToFileURL } from "node:url"
const T = await import(pathToFileURL(process.argv[2]).href)
const jsm = new URL("../examples/jsm/", pathToFileURL(process.argv[2]))
const { mergeVertices } = await import(new URL("utils/BufferGeometryUtils.js", jsm).href)
const { RoundedBoxGeometry } = await import(new URL("geometries/RoundedBoxGeometry.js", jsm).href)
const shape = (g) => ({
  position: [...g.attributes.position.array],
  normal: [...g.attributes.normal.array],
  uv: [...g.attributes.uv.array],
  index: g.index ? [...g.index.array] : null,
})
const plate = new T.Shape()
plate.moveTo(-3, -2)
plate.lineTo(2, -2).lineTo(3, -1).lineTo(3, 2)
plate.quadraticCurveTo(0, 3, -3, 2)
plate.closePath()
const hole = new T.Shape()
hole.moveTo(-1, -1)
hole.lineTo(1, -1).lineTo(1, 1).lineTo(-1, 1).closePath()
plate.holes.push(hole)
const bend = new T.CatmullRomCurve3(
  [[-8, 8, 3], [-6, 3.6, 2], [-4.6, 4.2, 1.7], [-4, 9, 1]].map((p) => new T.Vector3(...p)),
)
const profile = [[0, -0.2], [0.9, -0.2], [1, 0.1], [0.5, 0.1], [0, 0]]
const geometries = {
  openCylinder: shape(new T.CylinderGeometry(0.15, 1.9, 6.9, 8, 1, true)),
  roundedBox: shape(new RoundedBoxGeometry(1, 2, 3, 2, 0.2)),
  extrusion: shape(
    new T.ExtrudeGeometry(plate, {
      depth: 2, bevelSize: 0.1, bevelThickness: 0.3, bevelSegments: 2, curveSegments: 4,
    }),
  ),
  tube: shape(new T.TubeGeometry(bend, 12, 0.05, 6, false)),
  lathe: shape(new T.LatheGeometry(profile.map(([x, y]) => new T.Vector2(x, y)), 7).rotateX(1)),
  ring: shape(new T.RingGeometry(0.7, 0.9, 5, 1, -0.9, 1.9)),
  circle: shape(new T.CircleGeometry(0.5, 7)),
  box: shape(new T.BoxGeometry(1, 2, 3, 2, 1, 3)),
  plane: shape(new T.PlaneGeometry(2, 3, 2, 2)),
  sphere: shape(new T.SphereGeometry(1.5, 8, 6)),
  cylinder: shape(new T.CylinderGeometry(0.5, 1, 2, 7, 2)),
  cone: shape(new T.ConeGeometry(1, 2, 6)),
  icosahedron: shape(new T.IcosahedronGeometry(0.3, 0)),
  ball: shape(new T.IcosahedronGeometry(1, 2)),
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
    welded: (() => {
      const g = mergeVertices(new T.IcosahedronGeometry(1, 1).deleteAttribute("normal").deleteAttribute("uv").scale(1, 0.4, 2))
      g.computeVertexNormals()
      return { position: [...g.attributes.position.array], normal: [...g.attributes.normal.array], uv: [], index: [...g.index.array] }
    })(),
    child: child.matrixWorld.elements,
    projection: camera.projectionMatrix.elements,
    view: camera.matrixWorldInverse.elements,
    orthographic: flat.projectionMatrix.elements,
    color: new T.Color("#5d8fc4").toArray(),
  }),
)
