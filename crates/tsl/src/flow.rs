//! Statements: variables, assignments, branches and loops, recorded into the function being built.

use crate::{
    BuildContext, IntoNode, Node, Ty,
    node::{Kind, binary, whole},
};
use std::cell::RefCell;

pub(crate) type Block = Vec<Stmt>;

pub(crate) enum Stmt {
    Declare(Node),
    Assign(Node, Node),
    If(Vec<(Node, Block)>, Block),
    Loop {
        index: Node,
        count: Node,
        body: Block,
    },
    /// Evaluated for its effect.
    Do(Node),
    Word(&'static str),
}

thread_local! {
    static BLOCKS: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
}

fn record<R>(body: impl FnOnce() -> R) -> (Block, R) {
    /// Drops the block again if `body` panics.
    struct Open;
    impl Drop for Open {
        fn drop(&mut self) {
            if std::thread::panicking() {
                BLOCKS.with_borrow_mut(|blocks| blocks.pop());
            }
        }
    }
    BLOCKS.with_borrow_mut(|blocks| blocks.push(Vec::new()));
    let open = Open;
    let result = body();
    std::mem::forget(open);
    (BLOCKS.with_borrow_mut(|blocks| blocks.pop().unwrap()), result)
}

#[track_caller]
fn push(stmt: Stmt) {
    BLOCKS.with_borrow_mut(|blocks| {
        blocks.last_mut().expect("statements belong inside func(), when() or repeat()").push(stmt);
    });
}

/// `Fn(() => { … })()`: statements that work out one value.
pub fn func(body: impl FnOnce() -> Node) -> Node {
    let (block, result) = record(body);
    if block.is_empty() { result } else { Node::new(result.ty(), Kind::Block(block, result)) }
}

/// Statements with no value, as a compute kernel or a step of a material's setup.
pub fn steps(body: impl FnOnce()) -> Node {
    let (block, ()) = record(body);
    let nothing = Node::new(Ty::Void, Kind::Builtin(""));
    Node::new(Ty::Void, Kind::Block(block, nothing))
}

/// `Fn((builder) => { … })()`: built for each kind of object and material that uses it.
pub fn deferred(ty: Ty, setup: impl Fn(&BuildContext) -> Node + Send + Sync + 'static) -> Node {
    Node::new(ty, Kind::Deferred(Box::new(move |context| func(|| setup(context)))))
}

/// `If(cond, () => { … })`, to continue with [`Branch::else_when`] or [`Branch::otherwise`].
#[track_caller]
pub fn when(condition: Node, body: impl FnOnce()) -> Branch {
    let (block, ()) = record(body);
    push(Stmt::If(vec![(condition, block)], Vec::new()));
    Branch(())
}

pub struct Branch(());

impl Branch {
    fn amend(change: impl FnOnce(&mut Vec<(Node, Block)>, &mut Block)) {
        BLOCKS.with_borrow_mut(|blocks| match blocks.last_mut().and_then(|b| b.last_mut()) {
            Some(Stmt::If(arms, otherwise)) => change(arms, otherwise),
            _ => panic!("an else must directly follow its when()"),
        });
    }
    pub fn else_when(self, condition: Node, body: impl FnOnce()) -> Self {
        let (block, ()) = record(body);
        Self::amend(|arms, _| arms.push((condition, block)));
        self
    }
    pub fn otherwise(self, body: impl FnOnce()) {
        let (block, ()) = record(body);
        Self::amend(|_, otherwise| *otherwise = block);
    }
}

/// `Loop(count, ({ i }) => { … })`.
#[track_caller]
pub fn repeat(count: impl IntoNode, body: impl FnOnce(Node)) {
    let index = Node::new(Ty::INT, Kind::LoopIndex);
    let (body, ()) = record(|| body(index));
    push(Stmt::Loop { index, count: whole(count.into_node()).convert(Ty::INT), body });
}

/// `Break()`.
#[track_caller]
pub fn stop() {
    push(Stmt::Word("break"));
}
/// `Continue()`.
#[track_caller]
pub fn skip() {
    push(Stmt::Word("continue"));
}
/// `Discard()`.
#[track_caller]
pub fn discard() {
    push(Stmt::Word("discard"));
}
/// `workgroupBarrier()`.
#[track_caller]
pub fn workgroup_barrier() {
    push(Stmt::Word("workgroupBarrier()"));
}

impl Node {
    /// A variable that starts as this value, worked out here. Outside [`func`] it is a variable of
    /// the whole stage, for one of a material's nodes to leave a value in for another.
    pub fn to_var(self) -> Node {
        let var = Node::new(self.ty(), Kind::Var(Some(self)));
        BLOCKS.with_borrow_mut(|blocks| {
            if let Some(block) = blocks.last_mut() {
                block.push(Stmt::Declare(var));
            }
        });
        var
    }

    /// Runs this node for what it does, such as a texture store or steps built elsewhere.
    #[track_caller]
    pub fn run(self) {
        push(Stmt::Do(self));
    }

    /// Sets a variable, a property, an element of storage, or components of one.
    #[track_caller]
    pub fn assign(self, value: impl IntoNode) {
        push(Stmt::Assign(self, value.into_node().convert(self.ty())));
    }
    #[track_caller]
    pub fn add_assign(self, value: impl IntoNode) {
        self.assign(binary("+", self, value));
    }
    #[track_caller]
    pub fn sub_assign(self, value: impl IntoNode) {
        self.assign(binary("-", self, value));
    }
    #[track_caller]
    pub fn mul_assign(self, value: impl IntoNode) {
        self.assign(binary("*", self, value));
    }
    #[track_caller]
    pub fn div_assign(self, value: impl IntoNode) {
        self.assign(binary("/", self, value));
    }
}
