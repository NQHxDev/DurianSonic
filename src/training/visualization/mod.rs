//! Layer 2: Visualization module root (re-exports for internal use).
//!
//! This module organizes SVG/PNG rendering and bitmap font resources.
//! External consumers (reports.rs) import from this `mod.rs`,
//! while `svg.rs` and `png.rs` remain `pub(super)` to enforce FR-009's
//! visualization boundary.

mod fonts;
mod png;
mod svg;

pub(super) use png::render_confusion_matrix_png;
pub(super) use svg::render_confusion_matrix_svg;
