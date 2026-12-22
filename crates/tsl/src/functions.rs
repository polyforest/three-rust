use crate::{
    IntoNode, Join, Node, Sample, Scalar, TextureKind, TextureRef, Ty, UniformGroup, UniformRef, UniformSource,
    node::{Kind, binary, compare, meet, whole},
};

fn call(name: &'static str, ty: Ty, args: Vec<Node>) -> Node {
    Node::new(ty, Kind::Call(name, args))
}

/// Floats of one size: the largest among the arguments.
#[track_caller]
fn alike<const N: usize>(args: [Node; N]) -> (Ty, Vec<Node>) {
    let size = args.iter().map(|a| a.ty().size()).max().unwrap();
    // Integers stay integers when nothing else is among them.
    let firm = || args.iter().filter(|a| !a.is_number()).map(|a| a.ty().scalar());
    let first = firm().next().unwrap_or(Scalar::F32);
    let scalar = if firm().all(|s| s == first) { first } else { Scalar::F32 };
    let ty = Ty::of(size, scalar);
    for a in args {
        let own = a.ty().size();
        assert!(own == 1 || own == size, "arguments of {own} and {size} components");
    }
    (ty, args.into_iter().map(|a| a.convert(ty)).collect())
}

fn floats(x: Node) -> Node {
    x.convert(Ty::of(x.ty().size(), Scalar::F32))
}

// --- constructors -------------------------------------------------------------------------------

macro_rules! scalars {
    ($($name:ident $ty:ident;)*) => {$(
        #[track_caller]
        pub fn $name(value: impl IntoNode) -> Node { value.into_node().convert(Ty::$ty) }
    )*};
}
scalars! { float FLOAT; int INT; uint UINT; bool BOOL; }

#[track_caller]
fn vector(size: u8, scalar: Scalar, parts: Vec<Node>) -> Node {
    let ty = Ty::of(size, scalar);
    if let [one] = parts[..] {
        return one.convert(ty);
    }
    let given: u8 = parts.iter().map(|p| p.ty().size()).sum();
    assert!(given == size, "a vec{size} from {given} components");
    let parts = parts.into_iter().map(|p| p.convert(Ty::of(p.ty().size(), scalar))).collect();
    Node::new(ty, Kind::Convert(parts))
}
macro_rules! vectors {
    ($($name:ident $size:literal $scalar:ident;)*) => {$(
        /// From one value or a tuple: `vec3(1)`, `vec3((xy, 0))`.
        #[track_caller]
        pub fn $name(parts: impl Join) -> Node { vector($size, Scalar::$scalar, parts.parts()) }
    )*};
}
vectors! { vec2 2 F32; vec3 3 F32; vec4 4 F32; ivec2 2 I32; ivec3 3 I32; uvec2 2 U32; uvec3 3 U32; }

/// From three columns, or a larger matrix.
#[track_caller]
pub fn mat3(columns: impl Join) -> Node {
    matrix(3, columns.parts())
}
/// From four columns.
#[track_caller]
pub fn mat4(columns: impl Join) -> Node {
    matrix(4, columns.parts())
}
#[track_caller]
fn matrix(size: u8, parts: Vec<Node>) -> Node {
    if let [one] = parts[..] {
        return one.convert(Ty::Mat(size));
    }
    assert!(parts.len() == size as usize, "a mat{size} takes {size} columns");
    let column = Ty::Vec(size, Scalar::F32);
    Node::new(Ty::Mat(size), Kind::Convert(parts.into_iter().map(|p| p.convert(column)).collect()))
}

// --- maths --------------------------------------------------------------------------------------

macro_rules! unary {
    ($($name:ident $wgsl:literal;)*) => {
        $(pub fn $name(x: impl IntoNode) -> Node { x.into_node().$name() })*
        impl Node {$(
            pub fn $name(self) -> Node { let x = floats(self); call($wgsl, x.ty(), vec![x]) }
        )*}
    };
}
unary! {
    sin "sin"; cos "cos"; tan "tan"; asin "asin"; acos "acos"; atan "atan"; tanh "tanh"; cosh "cosh";
    exp "exp"; exp2 "exp2"; log "log"; log2 "log2"; sqrt "sqrt"; inverse_sqrt "inverseSqrt";
    floor "floor"; ceil "ceil"; round "round"; fract "fract"; normalize "normalize"; saturate "saturate";
    dfdx "dpdx"; dfdy "dpdy"; fwidth "fwidth";
}

impl Node {
    pub fn abs(self) -> Node {
        call("abs", self.ty(), vec![self])
    }
    pub fn sign(self) -> Node {
        call("sign", self.ty(), vec![self])
    }
    pub fn length(self) -> Node {
        call("length", Ty::FLOAT, vec![floats(self)])
    }
    pub fn one_minus(self) -> Node {
        1 - self
    }
    pub fn transpose(self) -> Node {
        call("transpose", self.ty(), vec![self])
    }
    #[track_caller]
    pub fn dot(self, other: impl IntoNode) -> Node {
        dot(self, other)
    }
    #[track_caller]
    pub fn cross(self, other: impl IntoNode) -> Node {
        cross(self, other)
    }
    #[track_caller]
    pub fn pow(self, power: impl IntoNode) -> Node {
        pow(self, power)
    }
    #[track_caller]
    pub fn min(self, other: impl IntoNode) -> Node {
        min(self, other)
    }
    #[track_caller]
    pub fn max(self, other: impl IntoNode) -> Node {
        max(self, other)
    }
    #[track_caller]
    pub fn clamp(self, low: impl IntoNode, high: impl IntoNode) -> Node {
        clamp(self, low, high)
    }
    #[track_caller]
    pub fn modulo(self, by: impl IntoNode) -> Node {
        modulo(self, by)
    }
    pub fn all(self) -> Node {
        call("all", Ty::BOOL, vec![self])
    }
    pub fn any(self) -> Node {
        call("any", Ty::BOOL, vec![self])
    }
}

pub fn abs(x: impl IntoNode) -> Node {
    x.into_node().abs()
}
pub fn sign(x: impl IntoNode) -> Node {
    x.into_node().sign()
}
pub fn length(x: impl IntoNode) -> Node {
    x.into_node().length()
}
#[track_caller]
pub fn distance(a: impl IntoNode, b: impl IntoNode) -> Node {
    (a.into_node() - b).length()
}
#[track_caller]
pub fn dot(a: impl IntoNode, b: impl IntoNode) -> Node {
    let (ty, args) = alike([a.into_node(), b.into_node()]);
    call("dot", Ty::Scalar(ty.scalar()), args)
}
#[track_caller]
pub fn cross(a: impl IntoNode, b: impl IntoNode) -> Node {
    let (ty, args) = alike([a.into_node(), b.into_node()]);
    assert!(ty == Ty::VEC3, "cross takes two vec3");
    call("cross", ty, args)
}
macro_rules! several {
    ($($name:ident $wgsl:literal ($($arg:ident),+);)*) => {$(
        #[track_caller]
        pub fn $name($($arg: impl IntoNode),+) -> Node {
            let (ty, args) = alike([$($arg.into_node()),+]);
            call($wgsl, ty, args)
        }
    )*};
}
several! {
    min "min" (a, b); max "max" (a, b); clamp "clamp" (x, low, high);
    pow "pow" (x, power); step "step" (edge, x); smoothstep "smoothstep" (low, high, x);
    atan2 "atan2" (y, x); reflect "reflect" (incident, normal);
}
/// `mix(a, b, t)`: `t` may be a number for vectors.
#[track_caller]
pub fn mix(a: impl IntoNode, b: impl IntoNode, t: impl IntoNode) -> Node {
    let (ty, args) = alike([a.into_node(), b.into_node(), t.into_node()]);
    call("mix", ty, args)
}
/// GLSL's `mod`, which takes the sign of `by`.
#[track_caller]
pub fn modulo(x: impl IntoNode, by: impl IntoNode) -> Node {
    let (x, by) = (x.into_node(), by.into_node());
    if !x.is_number() && x.ty().scalar() != Scalar::F32 {
        return binary("%", x, by);
    }
    x - by * (x / by).floor()
}

// --- logic --------------------------------------------------------------------------------------

macro_rules! logic {
    ($($name:ident $make:ident $op:literal;)*) => { impl Node {$(
        #[track_caller]
        pub fn $name(self, other: impl IntoNode) -> Node { $make($op, self, other) }
    )*} };
}
logic! {
    less_than compare "<"; less_than_equal compare "<="; greater_than compare ">"; greater_than_equal compare ">=";
    equal compare "=="; not_equal compare "!="; and binary "&&"; or binary "||";
    bit_and binary "&"; bit_or binary "|"; bit_xor binary "^";
}
impl Node {
    pub fn shift_left(self, by: impl IntoNode) -> Node {
        Node::new(self.ty(), Kind::Binary("<<", self, by.into_node().convert(Ty::UINT)))
    }
    pub fn shift_right(self, by: impl IntoNode) -> Node {
        Node::new(self.ty(), Kind::Binary(">>", self, by.into_node().convert(Ty::UINT)))
    }
}

/// `a` where `condition` holds, else `b`. Both are evaluated.
#[track_caller]
pub fn select(condition: Node, a: impl IntoNode, b: impl IntoNode) -> Node {
    let (a, b) = meet(a.into_node(), b.into_node());
    let (ty, mut args) = alike([b, a]);
    args.push(condition);
    call("select", ty, args)
}

// --- components ---------------------------------------------------------------------------------

macro_rules! swizzles {
    ($($name:ident)*) => { impl Node {$(
        #[track_caller]
        pub fn $name(self) -> Node { self.swizzle(stringify!($name)) }
    )*} };
}
swizzles! { x y z w xy xz yz yx zx zy zw xx yy zz ww xyz xzy yzx zxy zyx yxz xyww xyzw xxx yyy zzz }
impl Node {
    #[track_caller]
    pub fn r(self) -> Node {
        self.x()
    }
    #[track_caller]
    pub fn g(self) -> Node {
        self.y()
    }
    #[track_caller]
    pub fn b(self) -> Node {
        self.z()
    }
    #[track_caller]
    pub fn a(self) -> Node {
        self.w()
    }
    #[track_caller]
    pub fn rgb(self) -> Node {
        self.xyz()
    }
}

// --- inputs -------------------------------------------------------------------------------------

/// Values a [`uniform`] can start from.
pub trait UniformValue {
    const TY: Ty;
    fn components(self) -> Vec<f32>;
}
impl UniformValue for f32 {
    const TY: Ty = Ty::FLOAT;
    fn components(self) -> Vec<f32> {
        vec![self]
    }
}
macro_rules! uniform_arrays {
    ($($n:literal $ty:ident;)*) => {$(
        impl UniformValue for [f32; $n] {
            const TY: Ty = Ty::$ty;
            fn components(self) -> Vec<f32> { self.to_vec() }
        }
    )*};
}
uniform_arrays! { 2 VEC2; 3 VEC3; 4 VEC4; 9 MAT3; 16 MAT4; }

/// A value the program sets, uploaded for each object that reads it.
pub fn uniform<T: UniformValue>(value: T) -> Node {
    let uniform = UniformRef::new(T::TY, 0, UniformGroup::Object, UniformSource::Value, value.components());
    Node::new(T::TY, Kind::Uniform(uniform))
}
/// A value the program sets, uploaded once a pass: `uniform(x).setGroup(renderGroup)`.
pub fn render_uniform<T: UniformValue>(value: T) -> Node {
    let uniform = UniformRef::new(T::TY, 0, UniformGroup::Render, UniformSource::Value, value.components());
    Node::new(T::TY, Kind::Uniform(uniform))
}
/// `materialReference(property, type)`: a number of whichever material is drawn.
pub fn material_reference(property: &'static str, ty: Ty) -> Node {
    let source = UniformSource::Material(property);
    Node::new(ty, Kind::Uniform(UniformRef::new(ty, 0, UniformGroup::Object, source, Vec::new())))
}
pub(crate) fn builtin_uniform(name: &'static str, ty: Ty, group: UniformGroup) -> Node {
    Node::new(ty, Kind::Uniform(UniformRef::new(ty, 0, group, UniformSource::Builtin(name), Vec::new())))
}
/// `uniformArray`: `count` vectors, uploaded once a pass.
pub fn uniform_array(count: u32) -> UniformRef {
    UniformRef::new(Ty::VEC4, count, UniformGroup::Render, UniformSource::Value, vec![0.0; count as usize * 4])
}
impl UniformRef {
    #[track_caller]
    pub fn element(self, index: impl IntoNode) -> Node {
        assert!(self.0.count > 0, "this uniform isn't an array");
        Node::new(self.ty(), Kind::UniformElement(self, whole(index.into_node())))
    }
}
impl Node {
    /// The uniform behind a node made by [`uniform`] or [`render_uniform`], to set it.
    #[track_caller]
    pub fn as_uniform(self) -> UniformRef {
        match self.0.kind {
            Kind::Uniform(uniform) => uniform,
            _ => panic!("{self:?} isn't a uniform"),
        }
    }
}

/// A vertex attribute of the geometry, or one value for each instance.
pub fn attribute(name: &'static str, ty: Ty) -> Node {
    Node::new(ty, Kind::Attribute(name))
}
/// Worked out for each vertex and interpolated for the fragment.
pub fn varying(node: Node) -> Node {
    Node::new(node.ty(), Kind::Varying(node))
}
/// A named variable of the whole stage.
pub fn property(name: &'static str, ty: Ty) -> Node {
    Node::new(ty, Kind::Property { name, init: None, crosses: false })
}
/// A named variable the vertex stage sets and the fragment stage reads interpolated.
pub fn varying_property(name: &'static str, ty: Ty) -> Node {
    Node::new(ty, Kind::Property { name, init: None, crosses: true })
}

// --- textures -----------------------------------------------------------------------------------

impl TextureRef {
    #[track_caller]
    fn node(self, at: Node, layer: Option<Node>, how: Sample) -> Node {
        let load = matches!(how, Sample::Load(_));
        let size = if matches!(self.kind, TextureKind::D3 | TextureKind::Cube) { 3 } else { 2 };
        let at = at.convert(Ty::of(size, if load { Scalar::I32 } else { Scalar::F32 }));
        let depth = matches!(self.kind, TextureKind::Shadow | TextureKind::ShadowArray | TextureKind::Depth);
        let ty = if depth { Ty::FLOAT } else { Ty::VEC4 };
        Node::new(ty, Kind::Texture { texture: self, at, layer, how })
    }
    /// The size of a mip level in texels.
    pub fn size(self, level: impl IntoNode) -> Node {
        let n = if self.kind == TextureKind::D3 { 3 } else { 2 };
        Node::new(Ty::of(n, Scalar::U32), Kind::TextureSize(self, level.into_node().convert(Ty::INT)))
    }
}
/// `texture(map, uv)`, to refine with [`Node::level`], [`Node::layer`] and the rest.
#[track_caller]
pub fn texture(map: TextureRef, at: impl IntoNode) -> Node {
    map.node(at.into_node(), None, Sample::Auto)
}
/// `textureLoad`: one texel, unfiltered.
#[track_caller]
pub fn texture_load(map: TextureRef, at: impl IntoNode) -> Node {
    map.node(at.into_node(), None, Sample::Load(0.into_node().convert(Ty::INT)))
}
/// `textureStore` into a layer of a storage texture, as a statement.
#[track_caller]
pub fn texture_store(map: TextureRef, at: impl IntoNode, layer: impl IntoNode, value: impl IntoNode) {
    assert!(map.kind == TextureKind::StorageArray, "only a storage texture can be written");
    let at = at.into_node().convert(Ty::Vec(2, Scalar::I32));
    let value = value.into_node().convert(Ty::VEC4);
    let target = Node::new(Ty::Void, Kind::Texture { texture: map, at, layer: Some(int(layer)), how: Sample::Auto });
    call("textureStore", Ty::Void, vec![target, value]).run();
}
impl Node {
    #[track_caller]
    fn resample(self, change: impl FnOnce(&mut Option<Node>, &mut Sample)) -> Node {
        let Kind::Texture { texture, at, layer, how } = &self.0.kind else { panic!("{self:?} isn't a texture sample") };
        let (mut layer, mut how) = (*layer, *how);
        change(&mut layer, &mut how);
        Node::new(self.ty(), Kind::Texture { texture: *texture, at: *at, layer, how })
    }
    #[track_caller]
    pub fn level(self, level: impl IntoNode) -> Node {
        let level = level.into_node();
        self.resample(|_, how| {
            *how = match how {
                Sample::Load(_) => Sample::Load(whole(level)),
                _ => Sample::Level(level.convert(Ty::FLOAT)),
            }
        })
    }
    #[track_caller]
    pub fn bias(self, bias: impl IntoNode) -> Node {
        self.resample(|_, how| *how = Sample::Bias(float(bias)))
    }
    #[track_caller]
    pub fn grad(self, dx: Node, dy: Node) -> Node {
        self.resample(|_, how| *how = Sample::Grad(dx, dy))
    }
    /// How much of the shadow map's texels round the point lie beyond `depth`.
    #[track_caller]
    pub fn compare(self, depth: impl IntoNode) -> Node {
        self.resample(|_, how| *how = Sample::Compare(float(depth)))
    }
    /// The layer of an array texture.
    #[track_caller]
    pub fn layer(self, layer: impl IntoNode) -> Node {
        self.resample(|own, _| *own = Some(int(layer)))
    }
}

// --- WGSL ---------------------------------------------------------------------------------------

/// `wgslFn`: a function written in WGSL.
#[derive(Clone, Copy)]
pub struct WgslFn {
    name: &'static str,
    source: &'static str,
    ty: Ty,
    includes: &'static [WgslFn],
}
/// `source` declares `fn name(…)` returning `ty`, and may call the functions in `includes`.
pub const fn wgsl_fn(name: &'static str, ty: Ty, source: &'static str, includes: &'static [WgslFn]) -> WgslFn {
    WgslFn { name, source, ty, includes }
}
impl WgslFn {
    /// The arguments must have the declared types.
    pub fn call(self, args: &[Node]) -> Node {
        let includes = self.includes.iter().map(|f| f.call(&[])).collect();
        Node::new(self.ty, Kind::Custom { name: self.name, source: self.source, includes, args: args.to_vec() })
    }
}
