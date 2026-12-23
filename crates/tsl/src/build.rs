use crate::{
    Node, Sample, Scalar, StorageRef, TextureKind, TextureRef, Ty, UniformGroup, UniformRef,
    flow::{Block, Stmt},
    node::Kind,
};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
};

/// What is being drawn, for [`deferred`](crate::deferred) nodes.
#[derive(Clone, Debug, Default)]
pub struct BuildContext {
    pub attributes: HashSet<&'static str>,
    pub double_sided: bool,
    pub back_side: bool,
    pub flat_shading: bool,
    /// Drawing to a texture rather than the canvas.
    pub render_target: bool,
    /// The vertex in view space, if not where the object's matrix puts `position_local`.
    pub view_position: Option<Node>,
}

/// A vertex and a fragment shader to compile.
pub struct Render<'a> {
    pub context: &'a BuildContext,
    /// Statements that move the vertex, run first.
    pub setup: Option<Node>,
    /// The vertex in clip space.
    pub position: Node,
    /// What the fragment writes to each target. Empty for depth alone.
    pub outputs: &'a [Node],
    /// The depth the fragment writes, if not its own.
    pub depth: Option<Node>,
    /// Statements for the fragment without colour, such as a discard in a shadow map.
    pub fragment: Option<Node>,
}

pub struct Compute<'a> {
    pub context: &'a BuildContext,
    pub kernel: Node,
    pub workgroup_size: [u32; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Attribute {
    pub name: &'static str,
    pub ty: Ty,
    pub location: u32,
}

#[derive(Clone, Copy)]
pub struct UniformSlot {
    pub uniform: UniformRef,
    /// In bytes.
    pub offset: u32,
}

/// One uniform buffer: `@group(0)` holds the render group's, `@group(1)` the object's.
#[derive(Clone, Default)]
pub struct UniformBlock {
    pub slots: Vec<UniformSlot>,
    /// In bytes, a multiple of 16.
    pub size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    Texture(TextureRef),
    /// The sampler of the texture with this id. `compares` for shadow maps.
    Sampler {
        texture: u32,
        compares: bool,
    },
    Storage {
        buffer: StorageRef,
        writable: bool,
    },
}

/// A resource in `@group(2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    pub binding: u32,
    pub kind: BindingKind,
    pub vertex: bool,
    pub fragment: bool,
}

/// WGSL and what to bind to it. Entry points are `vs`, `fs` and `cs`.
#[derive(Clone)]
pub struct Program {
    pub wgsl: String,
    pub attributes: Vec<Attribute>,
    pub render: UniformBlock,
    pub object: UniformBlock,
    pub bindings: Vec<Binding>,
    pub has_fragment: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Stage {
    Vertex,
    Fragment,
    Compute,
}

struct Scope {
    names: HashMap<u32, String>,
    code: String,
}

struct Builder<'a> {
    context: &'a BuildContext,
    stage: Stage,
    uses: HashMap<u32, u32>,
    resolved: HashMap<u32, Node>,
    scopes: Vec<Scope>,
    /// Statements that run before the stage's own.
    prologue: Scope,
    /// Whether those are being written now.
    starting: bool,
    prepared: HashSet<(Stage, u32)>,
    privates: Vec<(String, Ty)>,
    declared: HashSet<String>,
    varyings: Vec<(Node, Ty)>,
    varying_of: HashMap<u32, usize>,
    attributes: Vec<Attribute>,
    builtins: Vec<(Stage, &'static str)>,
    uniforms: [Vec<UniformRef>; 2],
    bindings: Vec<Binding>,
    written: HashSet<u32>,
    functions: Vec<&'static str>,
    next: u32,
}

impl Compute<'_> {
    pub fn build(&self) -> Program {
        let mut b = Builder::new(self.context, Stage::Compute);
        b.count(self.kernel);
        let body = b.stage(Stage::Compute, |b| {
            b.expr(self.kernel);
        });
        let [x, y, z] = self.workgroup_size;
        let inputs = b.builtin_params(Stage::Compute);
        let entry = format!("@compute @workgroup_size({x}, {y}, {z})\nfn cs({}) {{\n{body}}}\n", inputs.join(", "));
        b.finish(entry, false)
    }
}

impl Render<'_> {
    pub fn build(&self) -> Program {
        let mut b = Builder::new(self.context, Stage::Fragment);
        for node in
            self.outputs.iter().chain(&self.depth).chain(&self.fragment).chain(&self.setup).chain([&self.position])
        {
            b.count(*node);
        }
        let has_fragment = !self.outputs.is_empty() || self.depth.is_some() || self.fragment.is_some();
        // The fragment first: it decides what the vertex stage must pass on.
        let fragment = has_fragment.then(|| {
            b.stage(Stage::Fragment, |b| {
                if let Some(steps) = self.fragment {
                    b.expr(steps);
                }
                let mut values: Vec<_> = self.outputs.iter().map(|o| b.expr(o.convert(Ty::VEC4))).collect();
                values.extend(self.depth.map(|depth| b.expr(depth.convert(Ty::FLOAT))));
                if !values.is_empty() {
                    b.line(format!("return Targets({});", values.join(", ")));
                }
            })
        });
        let vertex = b.stage(Stage::Vertex, |b| {
            if let Some(steps) = self.setup {
                b.expr(steps);
            }
            b.line("var out: Varyings;".into());
            let position = b.expr(self.position);
            b.line(format!("out.clip = {position};"));
            for i in 0..b.varyings.len() {
                let value = b.expr(b.varyings[i].0);
                b.line(format!("out.v{i} = {value};"));
            }
            b.line("return out;".into());
        });

        let mut code = String::from("struct Varyings {\n  @builtin(position) clip: vec4<f32>,\n");
        for (i, (_, ty)) in b.varyings.iter().enumerate() {
            let flat = if ty.scalar() == Scalar::F32 { "" } else { "@interpolate(flat, either) " };
            writeln!(code, "  @location({i}) {flat}v{i}: {},", ty.wgsl()).unwrap();
        }
        code.push_str("}\n");
        let mut inputs = b.builtin_params(Stage::Vertex);
        inputs.extend(b.attributes.iter().map(|a| format!("@location({}) a_{}: {}", a.location, a.name, a.ty.wgsl())));
        writeln!(code, "@vertex\nfn vs({}) -> Varyings {{\n{vertex}}}", inputs.join(", ")).unwrap();
        if let Some(fragment) = fragment {
            let mut result = "";
            if !self.outputs.is_empty() || self.depth.is_some() {
                code.push_str("struct Targets {\n");
                for i in 0..self.outputs.len() {
                    writeln!(code, "  @location({i}) t{i}: vec4<f32>,").unwrap();
                }
                if self.depth.is_some() {
                    code.push_str("  @builtin(frag_depth) depth: f32,\n");
                }
                code.push_str("}\n");
                result = "-> Targets ";
            }
            let mut inputs = vec!["in: Varyings".to_owned()];
            inputs.extend(b.builtin_params(Stage::Fragment));
            writeln!(code, "@fragment\nfn fs({}) {result}{{\n{fragment}}}", inputs.join(", ")).unwrap();
        }
        b.finish(code, has_fragment)
    }
}

impl<'a> Builder<'a> {
    fn new(context: &'a BuildContext, stage: Stage) -> Self {
        Self {
            context,
            stage,
            uses: HashMap::new(),
            resolved: HashMap::new(),
            scopes: Vec::new(),
            prologue: Scope { names: HashMap::new(), code: String::new() },
            starting: false,
            prepared: HashSet::new(),
            privates: Vec::new(),
            declared: HashSet::new(),
            varyings: Vec::new(),
            varying_of: HashMap::new(),
            attributes: Vec::new(),
            builtins: Vec::new(),
            uniforms: [Vec::new(), Vec::new()],
            bindings: Vec::new(),
            written: HashSet::new(),
            functions: Vec::new(),
            next: 0,
        }
    }

    // --- counting uses, to name only what is shared ---

    fn count(&mut self, node: Node) {
        let uses = self.uses.entry(node.id()).or_insert(0);
        *uses += 1;
        if *uses > 1 {
            return;
        }
        match &node.0.kind {
            Kind::Binary(_, a, b) | Kind::Element(a, b) => {
                self.count(*a);
                self.count(*b);
            }
            Kind::Unary(_, a)
            | Kind::Swizzle(a, _)
            | Kind::Varying(a)
            | Kind::UniformElement(_, a)
            | Kind::Storage(_, a)
            | Kind::TextureSize(_, a) => self.count(*a),
            Kind::Call(_, args) | Kind::Convert(args) | Kind::Custom { args, .. } => {
                args.iter().for_each(|a| self.count(*a));
            }
            Kind::Texture { at, layer, how, .. } => {
                self.count(*at);
                layer.iter().for_each(|l| self.count(*l));
                match how {
                    Sample::Auto => {}
                    Sample::Level(a) | Sample::Bias(a) | Sample::Compare(a) | Sample::Load(a) => self.count(*a),
                    Sample::Grad(a, b) => {
                        self.count(*a);
                        self.count(*b);
                    }
                }
            }
            Kind::Var(init) | Kind::Property { init, .. } => init.iter().for_each(|i| self.count(*i)),
            Kind::Block(block, result) => {
                self.count_block(block);
                self.count(*result);
            }
            Kind::Deferred(setup) => {
                let built = setup(self.context).convert(node.ty());
                self.resolved.insert(node.id(), built);
                self.count(built);
            }
            Kind::Number(_)
            | Kind::Bool(_)
            | Kind::Uniform(_)
            | Kind::Attribute(_)
            | Kind::Builtin(_)
            | Kind::LoopIndex => {}
        }
    }

    fn count_block(&mut self, block: &Block) {
        for stmt in block {
            match stmt {
                Stmt::Declare(node) | Stmt::Do(node) => self.count(*node),
                Stmt::Assign(target, value) => {
                    self.count(*target);
                    self.count(*value);
                    if let Some(buffer) = stored(*target) {
                        self.written.insert(buffer.id);
                    }
                }
                Stmt::If(arms, otherwise) => {
                    for (condition, block) in arms {
                        self.count(*condition);
                        self.count_block(block);
                    }
                    self.count_block(otherwise);
                }
                Stmt::Loop { count, body, .. } => {
                    self.count(*count);
                    self.count_block(body);
                }
                Stmt::Word(_) => {}
            }
        }
    }

    // --- code ---

    fn stage(&mut self, stage: Stage, body: impl FnOnce(&mut Self)) -> String {
        self.stage = stage;
        self.prologue = Scope { names: HashMap::new(), code: String::new() };
        self.scopes = vec![Scope { names: HashMap::new(), code: String::new() }];
        body(self);
        let own = self.scopes.pop().unwrap().code;
        std::mem::take(&mut self.prologue.code) + &own
    }

    fn line(&mut self, line: String) {
        let code = &mut self.scopes.last_mut().unwrap().code;
        code.push_str("  ");
        code.push_str(&line);
        code.push('\n');
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("{prefix}{}", self.next)
    }

    fn name(&mut self, node: Node, name: String) {
        self.scopes.last_mut().unwrap().names.insert(node.id(), name);
    }

    fn known(&self, node: Node) -> Option<String> {
        self.scopes.iter().rev().chain([&self.prologue]).find_map(|s| s.names.get(&node.id()).cloned())
    }

    /// Runs `body` as the stage's first statements, whatever block is open.
    fn at_start(&mut self, body: impl FnOnce(&mut Self)) {
        // A starting value that needs another: the other one goes first, right here.
        if std::mem::replace(&mut self.starting, true) {
            return body(self);
        }
        let prologue = std::mem::replace(&mut self.prologue, Scope { names: HashMap::new(), code: String::new() });
        let open = std::mem::replace(&mut self.scopes, vec![prologue]);
        body(self);
        self.prologue = self.scopes.pop().unwrap();
        self.scopes = open;
        self.starting = false;
    }

    fn block(&mut self, block: &Block) {
        for stmt in block {
            match stmt {
                Stmt::Declare(var) => {
                    let Kind::Var(Some(init)) = &var.0.kind else { unreachable!() };
                    let value = self.expr(*init);
                    let name = self.fresh("var");
                    self.line(format!("var {name}: {} = {value};", var.ty().wgsl()));
                    self.name(*var, name);
                }
                Stmt::Assign(target, value) => self.assign(*target, *value),
                Stmt::Do(node) => {
                    let code = self.expr(*node);
                    if !code.is_empty() {
                        self.line(format!("{code};"));
                    }
                }
                Stmt::Word(word) => self.line(format!("{word};")),
                Stmt::If(arms, otherwise) => {
                    // Later conditions sit inside the else, so what they need is worked out there.
                    for (condition, block) in arms {
                        let condition = self.expr(*condition);
                        self.line(format!("if ({condition}) {{"));
                        self.nested(|b| b.block(block));
                        self.line("} else {".into());
                        self.scopes.push(Scope { names: HashMap::new(), code: String::new() });
                    }
                    self.block(otherwise);
                    for _ in arms {
                        let inner = self.scopes.pop().unwrap();
                        self.scopes.last_mut().unwrap().code.push_str(&inner.code);
                        self.line("}".into());
                    }
                }
                Stmt::Loop { index, count, body } => {
                    let count = self.expr(*count);
                    // Not "i": the 32nd name would hide a type.
                    let i = self.fresh("turn");
                    self.line(format!("for (var {i}: i32 = 0; {i} < {count}; {i}++) {{"));
                    self.nested(|b| {
                        b.name(*index, i);
                        b.block(body);
                    });
                    self.line("}".into());
                }
            }
        }
    }

    fn nested(&mut self, body: impl FnOnce(&mut Self)) {
        self.scopes.push(Scope { names: HashMap::new(), code: String::new() });
        body(self);
        let inner = self.scopes.pop().unwrap();
        self.scopes.last_mut().unwrap().code.push_str(&inner.code);
    }

    fn assign(&mut self, target: Node, value: Node) {
        let value = self.expr(value);
        // WGSL sets one component at a time.
        if let Kind::Swizzle(base, order) = &target.0.kind
            && order.len() > 1
        {
            let base = self.place(*base);
            let parts = self.fresh("parts");
            self.line(format!("let {parts} = {value};"));
            for (from, to) in "xyzw".chars().zip(order.chars()) {
                self.line(format!("{base}.{to} = {parts}.{from};"));
            }
            return;
        }
        let target = self.place(target);
        self.line(format!("{target} = {value};"));
    }

    /// Something that can be assigned to.
    fn place(&mut self, node: Node) -> String {
        match &node.0.kind {
            Kind::Swizzle(base, order) => format!("{}.{order}", self.place(*base)),
            Kind::Element(base, index) => {
                let index = self.expr(*index);
                format!("{}[{index}]", self.place(*base))
            }
            Kind::Property { crosses: true, .. } if self.stage == Stage::Fragment => {
                panic!("{node:?} belongs to the vertex stage: the fragment can't set it")
            }
            Kind::Var(_) | Kind::Property { .. } => self.expr(node),
            Kind::Storage(buffer, index) => self.storage(*buffer, *index),
            _ => panic!("{node:?} can't be assigned to: make it a variable with to_var()"),
        }
    }

    fn expr(&mut self, node: Node) -> String {
        if let Some(name) = self.known(node) {
            return name;
        }
        let code = self.raw(node);
        // Name what is shared. Reads of variables stay reads, to see later changes.
        let shared = self.uses.get(&node.id()).is_some_and(|n| *n > 1)
            && node.ty() != Ty::Void
            && matches!(
                node.0.kind,
                Kind::Binary(..)
                    | Kind::Unary(..)
                    | Kind::Call(..)
                    | Kind::Convert(_)
                    | Kind::Custom { .. }
                    | Kind::Texture { .. }
                    | Kind::TextureSize(..)
                    | Kind::Block(..)
                    | Kind::Deferred(_)
            )
            || self.stage == Stage::Vertex && matches!(node.0.kind, Kind::Varying(_));
        if !shared {
            return code;
        }
        let name = self.fresh("n");
        self.line(format!("let {name} = {code};"));
        self.name(node, name.clone());
        name
    }

    fn list(&mut self, nodes: &[Node]) -> String {
        nodes.iter().map(|n| self.expr(*n)).collect::<Vec<_>>().join(", ")
    }

    fn raw(&mut self, node: Node) -> String {
        match &node.0.kind {
            Kind::Number(value) => number(*value as f32),
            Kind::Bool(value) => value.to_string(),
            Kind::Binary(op, a, b) => {
                let (a, b) = (self.expr(*a), self.expr(*b));
                format!("({a} {op} {b})")
            }
            Kind::Unary(op, a) => format!("({op}{})", self.expr(*a)),
            Kind::Call("textureStore", args) => {
                let Kind::Texture { texture, at, layer: Some(layer), .. } = &args[0].0.kind else { unreachable!() };
                let map = self.bind(BindingKind::Texture(*texture), format!("t{}", texture.id));
                let rest = self.list(&[*at, *layer, args[1]]);
                format!("textureStore({map}, {rest})")
            }
            Kind::Call(name, args) => {
                // Only fragments know their neighbours.
                assert!(
                    self.stage == Stage::Fragment || !matches!(*name, "dpdx" | "dpdy" | "fwidth"),
                    "{name} works in the fragment stage only"
                );
                format!("{name}({})", self.list(args))
            }
            Kind::Convert(args) => {
                if let ([one], Ty::Scalar(s @ (Scalar::I32 | Scalar::U32))) = (&args[..], node.ty())
                    && let Kind::Number(value) = one.0.kind
                {
                    let suffix = if s == Scalar::I32 { "i" } else { "u" };
                    return format!("{}{suffix}", value as i64);
                }
                format!("{}({})", node.ty().wgsl(), self.list(args))
            }
            Kind::Custom { name, source, includes, args } => {
                self.declare_function(source, includes);
                format!("{name}({})", self.list(args))
            }
            Kind::Swizzle(base, order) => format!("{}.{order}", self.expr(*base)),
            Kind::Element(base, index) => {
                let (base, index) = (self.expr(*base), self.expr(*index));
                format!("{base}[{index}]")
            }
            Kind::Uniform(uniform) => self.uniform(*uniform),
            Kind::UniformElement(uniform, index) => {
                let index = self.expr(*index);
                format!("{}[{index}]", self.uniform(*uniform))
            }
            Kind::Attribute(name) => {
                if self.stage == Stage::Fragment {
                    return self.varying(node, node);
                }
                if !self.attributes.iter().any(|a| a.name == *name) {
                    let location = self.attributes.len() as u32;
                    self.attributes.push(Attribute { name, ty: node.ty(), location });
                }
                format!("a_{name}")
            }
            Kind::Varying(value) => match self.stage {
                Stage::Fragment => self.varying(node, *value),
                _ => self.expr(*value),
            },
            Kind::Builtin("") => String::new(),
            Kind::Builtin("position") => {
                assert!(self.stage == Stage::Fragment, "only fragments know where they are on the screen");
                "in.clip".into()
            }
            // An index reaches the fragment through a varying.
            Kind::Builtin("vertex_index" | "instance_index") if self.stage == Stage::Fragment => {
                self.varying(node, node)
            }
            Kind::Builtin(name) => {
                if !self.builtins.contains(&(self.stage, name)) {
                    self.builtins.push((self.stage, name));
                }
                format!("b_{name}")
            }
            Kind::Texture { texture, at, layer, how } => self.texture(*texture, *at, *layer, *how),
            Kind::TextureSize(texture, level) => {
                let map = self.bind(BindingKind::Texture(*texture), format!("t{}", texture.id));
                if texture.kind == TextureKind::StorageArray {
                    return format!("textureDimensions({map})");
                }
                format!("textureDimensions({map}, {})", self.expr(*level))
            }
            Kind::Storage(buffer, index) => self.storage(*buffer, *index),
            Kind::Var(init) => {
                let name = format!("p{}", node.id());
                self.private(node, &name, *init);
                name
            }
            Kind::Property { name, init, crosses } => {
                if *crosses && self.stage == Stage::Fragment {
                    return self.varying(node, node);
                }
                self.private(node, name, *init);
                (*name).into()
            }
            Kind::Block(block, result) => {
                self.block(block);
                self.expr(*result)
            }
            Kind::Deferred(_) => self.expr(self.resolved[&node.id()]),
            Kind::LoopIndex => panic!("a loop's index was used outside its loop"),
        }
    }

    /// A variable of the module, set to where it starts before the stage's own statements.
    fn private(&mut self, node: Node, name: &str, init: Option<Node>) {
        if self.declared.insert(name.to_owned()) {
            self.privates.push((name.to_owned(), node.ty()));
        }
        if let Some(init) = init
            && self.prepared.insert((self.stage, node.id()))
        {
            self.at_start(|b| {
                let value = b.expr(init);
                b.line(format!("{name} = {value};"));
            });
        }
    }

    fn varying(&mut self, node: Node, value: Node) -> String {
        let index = *self.varying_of.entry(node.id()).or_insert_with(|| {
            self.varyings.push((value, value.ty()));
            self.varyings.len() - 1
        });
        format!("in.v{index}")
    }

    fn uniform(&mut self, uniform: UniformRef) -> String {
        let (block, list) = match uniform.group() {
            UniformGroup::Render => ("render", 0),
            UniformGroup::Object => ("object", 1),
        };
        if !self.uniforms[list].iter().any(|u| u.id() == uniform.id()) {
            self.uniforms[list].push(uniform);
        }
        format!("{block}.u{}", uniform.id())
    }

    fn bind(&mut self, kind: BindingKind, name: String) -> String {
        let (vertex, fragment) = (self.stage == Stage::Vertex, self.stage == Stage::Fragment);
        if let Some(own) = self.bindings.iter_mut().find(|b| b.kind == kind) {
            own.vertex |= vertex;
            own.fragment |= fragment;
        } else {
            let binding = self.bindings.len() as u32;
            self.bindings.push(Binding { binding, kind, vertex, fragment });
        }
        name
    }

    fn storage(&mut self, buffer: StorageRef, index: Node) -> String {
        let writable = self.written.contains(&buffer.id);
        let name = self.bind(BindingKind::Storage { buffer, writable }, format!("s{}", buffer.id));
        let index = self.expr(index);
        format!("{name}[{index}]")
    }

    fn texture(&mut self, texture: TextureRef, at: Node, layer: Option<Node>, how: Sample) -> String {
        let map = self.bind(BindingKind::Texture(texture), format!("t{}", texture.id));
        let mut args = vec![map];
        let is_array = matches!(texture.kind, TextureKind::D2Array | TextureKind::ShadowArray);
        assert!(is_array == layer.is_some(), "array textures, and only they, need a layer()");
        if !matches!(how, Sample::Load(_)) {
            let compares = matches!(how, Sample::Compare(_));
            assert!(compares == texture.kind.compares(), "shadow maps, and only they, are read with compare()");
            let sampler = BindingKind::Sampler { texture: texture.id, compares };
            args.push(self.bind(sampler, format!("t{}_sampler", texture.id)));
        }
        args.push(self.expr(at));
        if let Some(layer) = layer {
            args.push(self.expr(layer));
        }
        // Depth textures take whole mip levels.
        let level = |code: String| if texture.kind == TextureKind::Depth { format!("i32({code})") } else { code };
        let function = match how {
            Sample::Auto if self.stage == Stage::Fragment => "textureSample",
            Sample::Auto => {
                args.push(if texture.kind == TextureKind::Depth { "0" } else { "0.0" }.into());
                "textureSampleLevel"
            }
            Sample::Level(at) => {
                let at = self.expr(at);
                args.push(level(at));
                "textureSampleLevel"
            }
            Sample::Bias(by) => {
                args.push(self.expr(by));
                "textureSampleBias"
            }
            Sample::Grad(dx, dy) => {
                args.push(self.expr(dx));
                args.push(self.expr(dy));
                "textureSampleGrad"
            }
            Sample::Compare(depth) => {
                args.push(self.expr(depth));
                "textureSampleCompareLevel"
            }
            Sample::Load(level) => {
                args.push(self.expr(level));
                "textureLoad"
            }
        };
        format!("{function}({})", args.join(", "))
    }

    fn declare_function(&mut self, source: &'static str, includes: &[Node]) {
        if self.functions.contains(&source) {
            return;
        }
        for include in includes {
            if let Kind::Custom { source, includes, .. } = &include.0.kind {
                self.declare_function(source, includes);
            }
        }
        self.functions.push(source);
    }

    // --- the module ---

    fn builtin_params(&self, stage: Stage) -> Vec<String> {
        let own = self.builtins.iter().filter(|(s, _)| *s == stage);
        own.map(|(_, name)| {
            let ty = match *name {
                "front_facing" => "bool",
                "vertex_index" | "instance_index" => "u32",
                _ => "vec3<u32>",
            };
            format!("@builtin({name}) b_{name}: {ty}")
        })
        .collect()
    }

    fn finish(self, entries: String, has_fragment: bool) -> Program {
        // As in three.js: a texture may be read in a branch that only some of the pixels take. Browsers would refuse that.
        let mut wgsl = String::from("diagnostic(off, derivative_uniformity);\n");
        let mut blocks = [UniformBlock::default(), UniformBlock::default()];
        for (group, name) in ["render", "object"].into_iter().enumerate() {
            let uniforms = &self.uniforms[group];
            if uniforms.is_empty() {
                continue;
            }
            let block = &mut blocks[group];
            writeln!(wgsl, "struct Uniforms_{name} {{").unwrap();
            for uniform in uniforms {
                let count = uniform.0.count;
                let ty = uniform.ty();
                let (mut align, mut size) = ty.layout();
                let mut code = ty.wgsl();
                if count > 0 {
                    (align, size) = (16, size.next_multiple_of(16) * count);
                    code = format!("array<{code}, {count}>");
                }
                block.size = block.size.next_multiple_of(align);
                block.slots.push(UniformSlot { uniform: *uniform, offset: block.size });
                block.size += size;
                writeln!(wgsl, "  u{}: {code},", uniform.id()).unwrap();
            }
            block.size = block.size.next_multiple_of(16);
            writeln!(wgsl, "}}\n@group({group}) @binding(0) var<uniform> {name}: Uniforms_{name};").unwrap();
        }
        for Binding { binding, kind, .. } in &self.bindings {
            let declaration = match kind {
                BindingKind::Texture(t) => format!("var t{}: {}", t.id, t.kind.wgsl()),
                BindingKind::Sampler { texture, compares } => {
                    format!("var t{texture}_sampler: {}", if *compares { "sampler_comparison" } else { "sampler" })
                }
                BindingKind::Storage { buffer, writable } => format!(
                    "var<storage, {}> s{}: array<{}>",
                    if *writable { "read_write" } else { "read" },
                    buffer.id,
                    buffer.ty.wgsl()
                ),
            };
            writeln!(wgsl, "@group(2) @binding({binding}) {declaration};").unwrap();
        }
        for (name, ty) in &self.privates {
            writeln!(wgsl, "var<private> {name}: {};", ty.wgsl()).unwrap();
        }
        for source in &self.functions {
            wgsl.push_str(source);
            wgsl.push('\n');
        }
        wgsl.push_str(&entries);
        let [render, object] = blocks;
        Program { wgsl, attributes: self.attributes, render, object, bindings: self.bindings, has_fragment }
    }
}

/// The storage buffer an assignment writes to.
fn stored(target: Node) -> Option<StorageRef> {
    match &target.0.kind {
        Kind::Storage(buffer, _) => Some(*buffer),
        Kind::Swizzle(base, _) | Kind::Element(base, _) => stored(*base),
        _ => None,
    }
}

fn number(value: f32) -> String {
    assert!(value.is_finite(), "WGSL has no {value}");
    format!("{value:?}")
}
