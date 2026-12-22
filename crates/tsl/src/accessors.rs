//! What three.js calls accessors: the vertex, the object, the camera and the material being drawn.
//! Each is one node, however often it is asked for, so shaders share what they work out.

use crate::{
    Node, Scalar, StorageRef, TextureRef, Ty, UniformGroup, cross, deferred, dot, float, func,
    functions::{attribute, builtin_uniform, property, varying, varying_property},
    mat3, mat4, material_reference,
    node::Kind,
    normalize, select, steps, texture, vec2, vec3, vec4,
};
use std::sync::LazyLock;

macro_rules! accessors {
    ($($(#[$doc:meta])* $name:ident = $make:expr;)*) => {$(
        $(#[$doc])*
        pub fn $name() -> Node {
            static NODE: LazyLock<Node> = LazyLock::new(|| $make);
            *NODE
        }
    )*};
}
fn builtin(name: &'static str, ty: Ty) -> Node {
    Node::new(ty, Kind::Builtin(name))
}
fn starting(name: &'static str, ty: Ty, init: Node) -> Node {
    Node::new(ty, Kind::Property { name, init: Some(init), crosses: true })
}
fn object(name: &'static str, ty: Ty) -> Node {
    builtin_uniform(name, ty, UniformGroup::Object)
}
fn render(name: &'static str, ty: Ty) -> Node {
    builtin_uniform(name, ty, UniformGroup::Render)
}

accessors! {
    vertex_index = builtin("vertex_index", Ty::UINT);
    instance_index = builtin("instance_index", Ty::UINT);
    front_facing = builtin("front_facing", Ty::BOOL);
    global_id = builtin("global_invocation_id", Ty::Vec(3, Scalar::U32));
    local_id = builtin("local_invocation_id", Ty::Vec(3, Scalar::U32));
    workgroup_id = builtin("workgroup_id", Ty::Vec(3, Scalar::U32));
    /// Physical pixels from the top left.
    screen_coordinate = builtin("position", Ty::VEC4).xy();
    /// The depth being written.
    fragment_depth = builtin("position", Ty::VEC4).z();
    screen_size = render("screenSize", Ty::VEC2);
    screen_uv = screen_coordinate() / screen_size();

    camera_view_matrix = render("cameraViewMatrix", Ty::MAT4);
    camera_world_matrix = render("cameraWorldMatrix", Ty::MAT4);
    camera_projection_matrix = render("cameraProjectionMatrix", Ty::MAT4);
    camera_projection_matrix_inverse = render("cameraProjectionMatrixInverse", Ty::MAT4);
    camera_position = render("cameraPosition", Ty::VEC3);
    camera_near = render("cameraNear", Ty::FLOAT);
    camera_far = render("cameraFar", Ty::FLOAT);
    tone_mapping_exposure = render("toneMappingExposure", Ty::FLOAT);

    model_world_matrix = object("modelWorldMatrix", Ty::MAT4);
    /// Worked out in double precision on the CPU, so distant objects hold still.
    model_view_matrix = object("modelViewMatrix", Ty::MAT4);
    /// To world space.
    model_normal_matrix = object("modelNormalMatrix", Ty::MAT3);

    uv = attribute("uv", Ty::VEC2);
    vertex_color = attribute("color", Ty::VEC3);
    position_geometry = attribute("position", Ty::VEC3);
    normal_geometry = attribute("normal", Ty::VEC3);
    /// The vertex as instancing and the material's `position_node` move it.
    position_local = starting("positionLocal", Ty::VEC3, position_geometry());
    normal_local = starting("normalLocal", Ty::VEC3, normal_geometry());
    instance_color = varying_property("instanceColor", Ty::VEC3);
    position_world = varying((model_world_matrix() * vec4((position_local(), 1))).xyz());
    position_view = deferred(Ty::VEC3, |context| varying(match context.view_position {
        Some(own) => own,
        None => (model_view_matrix() * vec4((position_local(), 1))).xyz(),
    }));
    /// Where this copy stands, from the attributes of `Instances::matrices`.
    instance_matrix = deferred(Ty::MAT4, |context| {
        if !context.attributes.contains("instanceRow0") {
            return mat4(([1.0, 0.0, 0.0, 0.0f32], [0.0, 1.0, 0.0, 0.0f32], [0.0, 0.0, 1.0, 0.0f32], [0.0, 0.0, 0.0, 1.0f32]));
        }
        let [x, y, z] = ["instanceRow0", "instanceRow1", "instanceRow2"].map(|name| attribute(name, Ty::VEC4));
        mat4((x, y, z, [0.0, 0.0, 0.0, 1.0f32])).transpose()
    });
    /// Towards the camera, in view space.
    position_view_direction = normalize(-position_view());
    /// `cameraProjectionMatrix * modelViewMatrix * positionLocal`.
    model_view_projection = camera_projection_matrix() * vec4((position_view(), 1));

    /// 1 on front faces, −1 on back faces.
    face_direction = select(front_facing(), 1, -1);
    normal_world_geometry = varying(model_normal_matrix() * normal_local());
    /// The normal in view space, turned to the side being seen: smooth, or its face's with flat shading.
    normal_view_geometry = deferred(Ty::VEC3, |context| {
        if context.flat_shading {
            return normalize(cross(position_view().dfdx(), -position_view().dfdy()));
        }
        let n = normalize(varying((camera_view_matrix() * vec4((normal_world_geometry(), 0))).xyz()));
        if context.double_sided { n * face_direction() } else if context.back_side { -n } else { n }
    });
    /// The normal lighting uses, in view space: a material sets it before it lights.
    normal_view = property("normalView", Ty::VEC3);
    normal_world = normalize((camera_world_matrix() * vec4((normal_view(), 0))).xyz());

    // What a material works out before it is lit, for its later nodes to read and change.
    diffuse_color = property("DiffuseColor", Ty::VEC4);
    diffuse_contribution = property("DiffuseContribution", Ty::VEC3);
    roughness = property("Roughness", Ty::FLOAT);
    metalness = property("Metalness", Ty::FLOAT);
    specular_color = property("SpecularColor", Ty::VEC3);
    specular_color_blended = property("SpecularColorBlended", Ty::VEC3);
    specular_f90 = property("SpecularF90", Ty::FLOAT);
    emissive = property("EmissiveColor", Ty::VEC3);
    ambient_occlusion = property("AmbientOcclusion", Ty::FLOAT);
    /// The finished colour, before fog.
    output = property("Output", Ty::VEC4);

    material_color = material_reference("color", Ty::VEC3);
    material_opacity = material_reference("opacity", Ty::FLOAT);
    material_roughness = material_reference("roughness", Ty::FLOAT);
    material_metalness = material_reference("metalness", Ty::FLOAT);
    material_emissive = material_reference("emissive", Ty::VEC3);
    material_alpha_test = material_reference("alphaTest", Ty::FLOAT);
}

/// A tangent-space normal (−1 to 1) in view space, with its frame taken from how `at` changes
/// across the screen.
pub fn perturb_normal(tangent: Node, at: Node) -> Node {
    func(|| {
        let (p, n) = (position_view(), normal_view_geometry());
        let (px, py) = (p.dfdx().to_var(), p.dfdy().to_var());
        let (tx, ty) = (at.dfdx().to_var(), at.dfdy().to_var());
        let (q1, q0) = (cross(py, n), cross(n, px));
        let t = (q1 * tx.x() + q0 * ty.x()).to_var();
        let b = (q1 * tx.y() + q0 * ty.y()).to_var();
        let longest = dot(t, t).max(dot(b, b)).to_var();
        let scale = select(longest.equal(0), 0, longest.max(1e-30).inverse_sqrt());
        normalize(mat3((t * scale, b * scale, n)) * tangent)
    })
}

/// `bumpMap`: the smooth normal tilted by how a height map changes across the screen.
pub fn bump_map(height: TextureRef, at: Node, scale: impl crate::IntoNode) -> Node {
    let scale = scale.into_node();
    func(|| {
        let (p, n) = (position_view(), normal_view_geometry());
        let here = texture(height, at).x().to_var();
        let slope = vec2((texture(height, at + at.dfdx()).x() - here, texture(height, at + at.dfdy()).x() - here));
        let slope = (slope * scale).to_var();
        let (x, y) = (normalize(p.dfdx()).to_var(), normalize(p.dfdy()).to_var());
        let (r1, r2) = (cross(y, n).to_var(), cross(n, x));
        let det = (dot(x, r1) * face_direction()).to_var();
        normalize(det.abs() * n - det.sign() * (r1 * slope.x() + r2 * slope.y()))
    })
}

/// `SpriteNodeMaterial`: a `view_position_node` that turns a plane to face the camera.
pub fn face_camera() -> Node {
    let world = model_world_matrix();
    let size = vec2((world.element(0).xyz().length(), world.element(1).xyz().length()));
    let center = (model_view_matrix() * vec4((0, 0, 0, 1))).xyz();
    center + vec3((position_geometry().xy() * size, 0))
}

/// `transformNormal(normal, matrix)`: also right for matrices that stretch unevenly.
pub fn transform_normal(normal: Node, matrix: Node) -> Node {
    let m = mat3(matrix);
    let (x, y, z) = (m.element(0), m.element(1), m.element(2));
    let n = normal / vec3((dot(x, x), dot(y, y), dot(z, z)));
    m * n
}

/// `SkinnedMesh`: a statement that moves `position_local` and `normal_local` with four bones. `bones` has three rows
/// of a matrix for each, beginning with bone 0 at `first`; `joints` and `weights` say which move a vertex, and how
/// much.
pub fn skinning(bones: StorageRef, first: Node, joints: Node, weights: Node) -> Node {
    steps(|| {
        let first = first.convert(Ty::INT).to_var();
        let joints = (joints + 0.5).to_var();
        let joint =
            [joints.x(), joints.y(), joints.z(), joints.w()].map(|own| (own.convert(Ty::INT) * 3 + first).to_var());
        let weight = [weights.x(), weights.y(), weights.z(), weights.w()];
        let [x, y, z] = [0, 1, 2].map(|row| {
            let own = joint.map(|joint| bones.element(joint + row));
            (own[0] * weight[0] + own[1] * weight[1] + own[2] * weight[2] + own[3] * weight[3]).to_var()
        });
        let at = vec4((position_local(), 1)).to_var();
        let normal = normal_local().to_var();
        position_local().assign(vec3((dot(x, at), dot(y, at), dot(z, at))));
        normal_local().assign(normalize(vec3((dot(x.xyz(), normal), dot(y.xyz(), normal), dot(z.xyz(), normal)))));
    })
}

/// Encodes linear light for an sRGB display.
pub fn srgb_transfer_oetf(color: Node) -> Node {
    let c = color.max(0);
    let bright = c.pow(0.41666) * 1.055 - vec3(0.055);
    select(c.less_than_equal(0.0031308), c * 12.92, bright)
}
/// Decodes sRGB to linear light.
pub fn srgb_transfer_eotf(color: Node) -> Node {
    let bright = (color * 0.9478672986 + vec3(0.0521327014)).pow(2.4);
    select(color.less_than_equal(0.04045), color * 0.0773993808, bright)
}

/// three.js's ACES filmic curve.
pub fn aces_filmic_tone_mapping(color: Node, exposure: Node) -> Node {
    func(|| {
        let into = mat3(([0.59719, 0.076, 0.0284f32], [0.35458, 0.90834, 0.13383f32], [0.04823, 0.01566, 0.83777f32]));
        let back = mat3((
            [1.60475, -0.10208, -0.00327f32],
            [-0.53108, 1.10813, -0.07276f32],
            [-0.07367, -0.00605, 1.07602f32],
        ));
        let v = (into * (color * exposure / 0.6)).to_var();
        let a = v * (v + 0.0245786) - 0.000090537;
        let b = v * (v * 0.983729 + 0.432951) + 0.238081;
        (back * (a / b)).saturate()
    })
}

/// How far linear fog hides the fragment.
pub fn range_fog_factor(near: Node, far: Node) -> Node {
    crate::smoothstep(near, far, -position_view().z())
}

/// How far fog that thickens exponentially hides the fragment.
pub fn density_fog_factor(density: Node) -> Node {
    let depth = position_view().z();
    1 - (-(density * density * depth * depth)).exp()
}

/// Triangle-strip corners of a screen-filling quad, by vertex index, in clip space.
pub fn screen_quad() -> Node {
    let i = vertex_index();
    let corner = vec2((float(i.bit_and(1)), float(i.shift_right(1))));
    vec4((corner * 2 - 1, 0, 1))
}
