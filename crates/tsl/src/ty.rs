#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    F32,
    I32,
    U32,
    Bool,
}

impl Scalar {
    pub fn wgsl(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::Bool => "bool",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    /// The type of a statement.
    Void,
    Scalar(Scalar),
    Vec(u8, Scalar),
    /// A square matrix of floats.
    Mat(u8),
}

impl Ty {
    pub const FLOAT: Self = Self::Scalar(Scalar::F32);
    pub const INT: Self = Self::Scalar(Scalar::I32);
    pub const UINT: Self = Self::Scalar(Scalar::U32);
    pub const BOOL: Self = Self::Scalar(Scalar::Bool);
    pub const VEC2: Self = Self::Vec(2, Scalar::F32);
    pub const VEC3: Self = Self::Vec(3, Scalar::F32);
    pub const VEC4: Self = Self::Vec(4, Scalar::F32);
    pub const MAT3: Self = Self::Mat(3);
    pub const MAT4: Self = Self::Mat(4);

    pub fn of(size: u8, scalar: Scalar) -> Self {
        if size == 1 { Self::Scalar(scalar) } else { Self::Vec(size, scalar) }
    }

    /// Components, or columns of a matrix.
    pub fn size(self) -> u8 {
        match self {
            Self::Void => 0,
            Self::Scalar(_) => 1,
            Self::Vec(n, _) | Self::Mat(n) => n,
        }
    }

    pub fn scalar(self) -> Scalar {
        match self {
            Self::Scalar(s) | Self::Vec(_, s) => s,
            Self::Mat(_) | Self::Void => Scalar::F32,
        }
    }

    pub fn wgsl(self) -> String {
        match self {
            Self::Void => String::new(),
            Self::Scalar(s) => s.wgsl().into(),
            Self::Vec(n, s) => format!("vec{n}<{}>", s.wgsl()),
            Self::Mat(n) => format!("mat{n}x{n}<f32>"),
        }
    }

    /// Alignment and size in a uniform buffer, in bytes.
    pub fn layout(self) -> (u32, u32) {
        match self {
            Self::Void => (1, 0),
            Self::Scalar(_) => (4, 4),
            Self::Vec(2, _) => (8, 8),
            Self::Vec(n, _) => (16, n as u32 * 4),
            Self::Mat(n) => (16, n as u32 * 16),
        }
    }
}
