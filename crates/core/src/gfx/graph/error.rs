use std::fmt;

use super::Access;

/// A graph that cannot be compiled.
///
/// Every variant names the pass and resource involved and says what to do about
/// it, per architecture §6: the whole reason to derive barriers from
/// declarations is that a mistake becomes a message here instead of a race that
/// only reproduces on someone else's driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    DuplicateResource {
        name: &'static str,
    },
    DuplicatePass {
        name: &'static str,
    },
    /// One pass declared two accesses to the same resource. The compiler models
    /// a pass as a single point in time, so it has no way to order them.
    ConflictingAccess {
        pass: &'static str,
        resource: &'static str,
        first: Access,
        second: Access,
    },
    /// A transient read by a pass that no writer precedes: the pass would sample
    /// undefined memory.
    ReadBeforeWrite {
        pass: &'static str,
        resource: &'static str,
    },
    Cycle {
        passes: Vec<&'static str>,
    },
    /// A [`PassKind::Compute`](super::PassKind) pass declared an attachment.
    /// Attachments only exist inside a render pass, and a dispatch cannot be.
    AttachmentInComputePass {
        pass: &'static str,
        resource: &'static str,
        access: Access,
    },
    /// Two attachments of one pass at different extents: a render pass draws
    /// over one area, and an attachment smaller than it cannot be drawn into.
    AttachmentExtents {
        pass: &'static str,
        first: &'static str,
        second: &'static str,
    },
    /// Two attachments of one pass at different sample counts: a render pass
    /// rasterises at one, and every attachment but a resolve holds that many.
    AttachmentSamples {
        pass: &'static str,
        first: &'static str,
        second: &'static str,
    },
    /// An acceleration structure declared with an access that is an image's or
    /// a buffer's, or the reverse. The barrier derived from it would name a
    /// stage the resource is never touched through.
    NotAnAccelerationStructureAccess {
        pass: &'static str,
        resource: &'static str,
        access: Access,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::DuplicateResource { name } => write!(
                f,
                "render graph: two resources are named `{name}`; names identify \
                 resources in the frame inspector and the barrier plan, so they \
                 must be unique"
            ),
            GraphError::DuplicatePass { name } => write!(
                f,
                "render graph: two passes are named `{name}`; pass names key GPU \
                 timings, so they must be unique"
            ),
            GraphError::ConflictingAccess {
                pass,
                resource,
                first,
                second,
            } => write!(
                f,
                "render graph: pass `{pass}` declares `{resource}` as both \
                 {first:?} and {second:?}. A pass is one point in the schedule, \
                 so the two cannot be ordered against each other — split it into \
                 two passes, or declare the single access that covers both."
            ),
            GraphError::ReadBeforeWrite { pass, resource } => write!(
                f,
                "render graph: pass `{pass}` reads `{resource}`, which no earlier \
                 pass writes. A transient's contents do not survive a frame, so \
                 this samples undefined memory — register the producing pass, or \
                 import `{resource}` if something outside the graph fills it."
            ),
            GraphError::Cycle { passes } => write!(
                f,
                "render graph: passes {passes:?} form a dependency cycle — one of \
                 them reads what a later one writes. Break the cycle by \
                 splitting the shared resource into a written one and a read one."
            ),
            GraphError::AttachmentInComputePass {
                pass,
                resource,
                access,
            } => write!(
                f,
                "render graph: compute pass `{pass}` declares `{resource}` as \
                 {access:?}, but a dispatch runs outside any render pass and an \
                 attachment only exists inside one. Read it as Sampled or write \
                 it as StorageWrite, or make `{pass}` an inline pass."
            ),
            GraphError::AttachmentExtents {
                pass,
                first,
                second,
            } => write!(
                f,
                "render graph: pass `{pass}` attaches `{first}` and `{second}`, \
                 which are at different extents: one at the render extent, one \
                 at the output extent, or a fixed size. A render pass covers one \
                 area, so sample the one that is not the pass's target instead \
                 of attaching it."
            ),
            GraphError::AttachmentSamples {
                pass,
                first,
                second,
            } => write!(
                f,
                "render graph: pass `{pass}` attaches `{first}` and `{second}`, \
                 which have different sample counts. A render pass rasterises \
                 at one, so declare both at it, attach the single-sample one \
                 as the resolve of the other, or sample it instead."
            ),
            GraphError::NotAnAccelerationStructureAccess {
                pass,
                resource,
                access,
            } => write!(
                f,
                "render graph: pass `{pass}` declares `{resource}` as {access:?}. \
                 An acceleration structure is built, read by a build, or traced \
                 (AccelerationStructureBuild, AccelerationStructureInput, \
                 AccelerationStructureRead) and nothing else is: declare \
                 `{resource}` with an access that matches what it is."
            ),
        }
    }
}

impl std::error::Error for GraphError {}
