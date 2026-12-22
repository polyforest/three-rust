use crate::{BuildContext, Scalar, Ty, flow::Block};
use std::{
    fmt,
    hash::{Hash, Hasher},
    ops,
    sync::{
        RwLock,
        atomic::{AtomicU32, Ordering},
    },
};

/// A value in a shader: a handle to an expression.
#[derive(Clone, Copy)]
pub struct Node(pub(crate) &'static NodeData);

pub(crate) struct NodeData {
    pub id: u32,
    pub ty: Ty,
    pub kind: Kind,
}

pub(crate) type Setup = Box<dyn Fn(&BuildContext) -> Node + Send + Sync>;

pub(crate) enum Kind {
    /// A plain number, which takes the type of what it meets.
    Number(f64),
    Bool(bool),
    Binary(&'static str, Node, Node),
    Unary(&'static str, Node),
    Call(&'static str, Vec<Node>),
    /// A constructor or a conversion to this node's type.
    Convert(Vec<Node>),
    /// WGSL source declared once, and the function in it to call.
    Custom {
        name: &'static str,
        source: &'static str,
        includes: Vec<Node>,
        args: Vec<Node>,
    },
    Swizzle(Node, &'static str),
    Element(Node, Node),
    Uniform(UniformRef),
    UniformElement(UniformRef, Node),
    Attribute(&'static str),
    Varying(Node),
    Builtin(&'static str),
    Texture {
        texture: TextureRef,
        at: Node,
        layer: Option<Node>,
        how: Sample,
    },
    TextureSize(TextureRef, Node),
    Storage(StorageRef, Node),
    Var(Option<Node>),
    /// A named variable of the whole stage. `init` is worked out before anything else.
    /// `crosses`: the fragment stage reads what the vertex stage left in it.
    Property {
        name: &'static str,
        init: Option<Node>,
        crosses: bool,
    },
    Block(Block, Node),
    /// Built once the object and material being drawn are known.
    Deferred(Setup),
    LoopIndex,
}

static NEXT: AtomicU32 = AtomicU32::new(0);
fn next_id() -> u32 {
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Node {
    pub(crate) fn new(ty: Ty, kind: Kind) -> Self {
        Self(Box::leak(Box::new(NodeData { id: next_id(), ty, kind })))
    }

    pub fn id(self) -> u32 {
        self.0.id
    }

    pub fn ty(self) -> Ty {
        self.0.ty
    }

    pub(crate) fn is_number(self) -> bool {
        matches!(self.0.kind, Kind::Number(_))
    }

    /// This value as another type: splats a scalar, drops extra components, converts numbers.
    #[track_caller]
    pub fn convert(self, ty: Ty) -> Node {
        let from = self.ty();
        if from == ty && !self.is_number() {
            return self;
        }
        if let (Kind::Number(_), Ty::Scalar(Scalar::F32)) = (&self.0.kind, ty) {
            return self;
        }
        match (from, ty) {
            (Ty::Vec(a, _), Ty::Vec(..) | Ty::Scalar(_)) if a > ty.size() => {
                let part = self.swizzle(&"xyzw"[..ty.size() as usize]);
                part.convert(ty)
            }
            (Ty::Vec(3, Scalar::F32), Ty::VEC4) => crate::vec4((self, 1)),
            (Ty::Scalar(_), Ty::Vec(..)) | (Ty::Scalar(_), Ty::Scalar(_)) => Node::new(ty, Kind::Convert(vec![self])),
            (Ty::Vec(a, _), Ty::Vec(b, _)) if a == b => Node::new(ty, Kind::Convert(vec![self])),
            (Ty::Mat(4), Ty::Mat(3)) => Node::new(ty, Kind::Convert((0..3).map(|i| self.element(i).xyz()).collect())),
            _ => panic!("a {from:?} can't become a {ty:?}"),
        }
    }

    /// Any reading order of components, such as `"xyww"`.
    #[track_caller]
    pub fn swizzle(self, order: &str) -> Node {
        let size = self.ty().size();
        assert!(
            matches!(self.ty(), Ty::Vec(..)) && order.bytes().all(|c| b"xyzw"[..size as usize].contains(&c)),
            "a {:?} has no .{order}",
            self.ty()
        );
        let order: &'static str = Box::leak(order.to_owned().into_boxed_str());
        Node::new(Ty::of(order.len() as u8, self.ty().scalar()), Kind::Swizzle(self, order))
    }

    /// A column of a matrix or a component of a vector.
    #[track_caller]
    pub fn element(self, index: impl IntoNode) -> Node {
        let ty = match self.ty() {
            Ty::Mat(n) => Ty::Vec(n, Scalar::F32),
            Ty::Vec(_, s) => Ty::Scalar(s),
            other => panic!("a {other:?} has no elements"),
        };
        Node::new(ty, Kind::Element(self, whole(index.into_node())))
    }
}

/// An index: unsigned ones stay so.
pub(crate) fn whole(index: Node) -> Node {
    if index.ty() == Ty::UINT { index } else { index.convert(Ty::INT) }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}
impl Eq for Node {}
impl Hash for Node {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.id.hash(state);
    }
}
impl fmt::Debug for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({}, {:?})", self.0.id, self.0.ty)
    }
}

/// Anything that can stand in an expression: nodes, numbers and arrays of numbers.
pub trait IntoNode {
    fn into_node(self) -> Node;
}

impl IntoNode for Node {
    fn into_node(self) -> Node {
        self
    }
}
macro_rules! numbers {
    ($($t:ty)*) => {$(
        impl IntoNode for $t {
            fn into_node(self) -> Node {
                Node::new(Ty::FLOAT, Kind::Number(self as f64))
            }
        }
    )*};
}
numbers!(f32 f64 i32 u32 usize);
impl IntoNode for bool {
    fn into_node(self) -> Node {
        Node::new(Ty::BOOL, Kind::Bool(self))
    }
}
impl<const N: usize> IntoNode for [f32; N] {
    fn into_node(self) -> Node {
        const { assert!(N >= 2 && N <= 4) };
        Node::new(Ty::of(N as u8, Scalar::F32), Kind::Convert(self.iter().map(|v| v.into_node()).collect()))
    }
}

/// The parts of a vector: one value, or a tuple of them.
pub trait Join {
    fn parts(self) -> Vec<Node>;
}
impl<T: IntoNode> Join for T {
    fn parts(self) -> Vec<Node> {
        vec![self.into_node()]
    }
}
macro_rules! tuples {
    ($($($t:ident)+;)*) => {$(
        impl<$($t: IntoNode),+> Join for ($($t,)+) {
            #[allow(non_snake_case)]
            fn parts(self) -> Vec<Node> {
                let ($($t,)+) = self;
                vec![$($t.into_node()),+]
            }
        }
    )*};
}
tuples! { A B; A B C; A B C D; }

// --- operators ----------------------------------------------------------------------------------

/// Brings two operands to types WGSL takes together.
#[track_caller]
pub(crate) fn meet(a: Node, b: Node) -> (Node, Node) {
    let (x, y) = (a.ty(), b.ty());
    if matches!(x, Ty::Mat(_)) || matches!(y, Ty::Mat(_)) {
        return (a, b);
    }
    // A plain number takes the other's type, and floats win over integers.
    let scalar = match (a.is_number(), b.is_number()) {
        (true, false) => y.scalar(),
        (false, true) => x.scalar(),
        _ if x.scalar() == y.scalar() => x.scalar(),
        _ if x.scalar() == Scalar::F32 || y.scalar() == Scalar::F32 => Scalar::F32,
        _ => x.scalar(),
    };
    assert!(x.size() == y.size() || x.size() == 1 || y.size() == 1, "{x:?} and {y:?} don't go together");
    (a.convert(Ty::of(x.size(), scalar)), b.convert(Ty::of(y.size(), scalar)))
}

#[track_caller]
pub(crate) fn binary(op: &'static str, a: impl IntoNode, b: impl IntoNode) -> Node {
    let (a, b) = meet(a.into_node(), b.into_node());
    let ty = match (a.ty(), b.ty()) {
        (Ty::Mat(n), Ty::Vec(m, _)) if n == m => b.ty(),
        (Ty::Vec(m, _), Ty::Mat(n)) if n == m => a.ty(),
        (Ty::Mat(n), Ty::Mat(m)) if n == m => a.ty(),
        (Ty::Mat(_), Ty::Scalar(_)) => a.ty(),
        (Ty::Scalar(_), Ty::Mat(_)) => b.ty(),
        (Ty::Mat(_), _) | (_, Ty::Mat(_)) => panic!("{:?} {op} {:?}: sizes differ", a.ty(), b.ty()),
        (x, y) if x.size() >= y.size() => x,
        (_, y) => y,
    };
    Node::new(ty, Kind::Binary(op, a, b))
}

/// A comparison: a bool, or one for each component.
#[track_caller]
pub(crate) fn compare(op: &'static str, a: impl IntoNode, b: impl IntoNode) -> Node {
    let (a, b) = meet(a.into_node(), b.into_node());
    let size = a.ty().size().max(b.ty().size());
    let (a, b) = (a.convert(Ty::of(size, a.ty().scalar())), b.convert(Ty::of(size, b.ty().scalar())));
    Node::new(Ty::of(size, Scalar::Bool), Kind::Binary(op, a, b))
}

macro_rules! operators {
    ($($trait:ident $method:ident $op:literal;)*) => {$(
        impl<T: IntoNode> ops::$trait<T> for Node {
            type Output = Node;
            #[track_caller]
            fn $method(self, other: T) -> Node { binary($op, self, other) }
        }
        impl ops::$trait<Node> for f32 {
            type Output = Node;
            #[track_caller]
            fn $method(self, other: Node) -> Node { binary($op, self, other) }
        }
        impl ops::$trait<Node> for f64 {
            type Output = Node;
            #[track_caller]
            fn $method(self, other: Node) -> Node { binary($op, self, other) }
        }
        impl ops::$trait<Node> for i32 {
            type Output = Node;
            #[track_caller]
            fn $method(self, other: Node) -> Node { binary($op, self, other) }
        }
    )*};
}
operators! { Add add "+"; Sub sub "-"; Mul mul "*"; Div div "/"; }

impl ops::Neg for Node {
    type Output = Node;
    fn neg(self) -> Node {
        Node::new(self.ty(), Kind::Unary("-", self))
    }
}
impl ops::Not for Node {
    type Output = Node;
    fn not(self) -> Node {
        Node::new(self.ty(), Kind::Unary("!", self))
    }
}

// --- resources ----------------------------------------------------------------------------------

/// How often a uniform is uploaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UniformGroup {
    /// Once a pass: the camera, clocks, weather.
    Render,
    /// For every object that reads it.
    Object,
}

/// Where a uniform's value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UniformSource {
    /// What was last [set](UniformRef::set).
    Value,
    /// Something the renderer knows, such as `modelWorldMatrix`.
    Builtin(&'static str),
    /// A property of the material being drawn, such as `roughness`.
    Material(&'static str),
}

/// A value the program sets and shaders read.
#[derive(Clone, Copy)]
pub struct UniformRef(pub(crate) &'static UniformData);

pub(crate) struct UniformData {
    pub id: u32,
    pub ty: Ty,
    /// 0 for a single value.
    pub count: u32,
    pub group: UniformGroup,
    pub source: UniformSource,
    pub value: RwLock<Vec<f32>>,
}

impl UniformRef {
    pub(crate) fn new(ty: Ty, count: u32, group: UniformGroup, source: UniformSource, value: Vec<f32>) -> Self {
        Self(Box::leak(Box::new(UniformData { id: next_id(), ty, count, group, source, value: RwLock::new(value) })))
    }
    pub fn id(self) -> u32 {
        self.0.id
    }
    pub fn ty(self) -> Ty {
        self.0.ty
    }
    pub fn group(self) -> UniformGroup {
        self.0.group
    }
    pub fn source(self) -> UniformSource {
        self.0.source
    }
    /// Sets the components (matrices by column), tightly packed.
    pub fn set(self, value: &[f32]) {
        let mut own = self.0.value.write().unwrap();
        own.clear();
        own.extend_from_slice(value);
    }
    pub fn read<R>(self, read: impl FnOnce(&[f32]) -> R) -> R {
        read(&self.0.value.read().unwrap())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureKind {
    D2,
    D2Array,
    D3,
    Cube,
    /// Depth compared as it is sampled.
    Shadow,
    ShadowArray,
    /// Depth read as a number.
    Depth,
    /// Written by compute, holding `rgba16float`.
    StorageArray,
}

impl TextureKind {
    pub(crate) fn wgsl(self) -> &'static str {
        match self {
            Self::D2 => "texture_2d<f32>",
            Self::D2Array => "texture_2d_array<f32>",
            Self::D3 => "texture_3d<f32>",
            Self::Cube => "texture_cube<f32>",
            Self::Shadow | Self::Depth => "texture_depth_2d",
            Self::ShadowArray => "texture_depth_2d_array",
            Self::StorageArray => "texture_storage_2d_array<rgba16float, write>",
        }
    }
    pub(crate) fn compares(self) -> bool {
        matches!(self, Self::Shadow | Self::ShadowArray)
    }
}

/// A texture a shader reads, by the id the renderer knows it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureRef {
    pub id: u32,
    pub kind: TextureKind,
}

impl TextureRef {
    /// A new id. The renderer binds a texture to it.
    pub fn new(kind: TextureKind) -> Self {
        Self { id: next_id(), kind }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sample {
    Auto,
    Level(Node),
    Bias(Node),
    Grad(Node, Node),
    Compare(Node),
    /// One texel, by whole coordinates and mip level, unfiltered.
    Load(Node),
}

/// An array in GPU memory that shaders read, and compute shaders write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageRef {
    pub id: u32,
    pub ty: Ty,
    pub count: u32,
}

impl StorageRef {
    pub fn new(ty: Ty, count: u32) -> Self {
        Self { id: next_id(), ty, count }
    }
    pub fn element(self, index: impl IntoNode) -> Node {
        Node::new(self.ty, Kind::Storage(self, whole(index.into_node())))
    }
}
