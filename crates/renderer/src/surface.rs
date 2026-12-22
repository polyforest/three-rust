//! What NodeMaterial and MeshStandardNodeMaterial do to build a material's shaders.

use crate::{
    Blending, Material, Shading, Veil,
    lighting::{LightUniforms, lit_surface, matt_surface},
    material::{direct_specular, outgoing_light},
};
use three_tsl::*;

/// The nodes every material shares.
pub(crate) struct Shared {
    pub lights: LightUniforms,
    pub dfg: TextureRef,
    pub shadow_map: TextureRef,
    pub environment: TextureRef,
    pub environment_intensity: Node,
    pub fog_color: Node,
    /// Where fog starts and where it is complete, and its density if it is exponential instead.
    /// It is off while all are 0.
    pub fog: Node,
}

fn diffuse(material: &Material, context: &BuildContext) {
    let mut color = match material.color_node {
        Some(node) => vec4(node),
        None => vec4((material_color(), 1)),
    };
    if material.vertex_colors && context.attributes.contains("color") {
        color = color * vec4((vertex_color(), 1));
    }
    if context.attributes.contains("instanceTint") {
        color = color * vec4((attribute("instanceTint", Ty::VEC3), 1));
    }
    diffuse_color().assign(color);
    diffuse_color().w().mul_assign(material.opacity_node.map_or(material_opacity(), float));
    if material.alpha_test {
        when(diffuse_color().w().less_than_equal(material_alpha_test()), discard);
    }
    if !material.transparent {
        diffuse_color().w().assign(1);
    }
}

fn cut_out(mask: Option<Node>) {
    if let Some(mask) = mask {
        when(!mask, discard);
    }
}

fn standard(material: &Material, context: &BuildContext) {
    metalness().assign(material.metalness_node.map_or(material_metalness(), float));
    let mut rough = material.roughness_node.map_or(material_roughness(), float).max(0.0525);
    if context.attributes.contains("normal") {
        // Normals that turn within a pixel would sparkle.
        let turn = normal_view_geometry().dfdx().abs().max(normal_view_geometry().dfdy().abs()).to_var();
        rough = rough + turn.x().max(turn.y()).max(turn.z());
    }
    roughness().assign(rough.min(1));
    specular_color().assign(vec3(0.04));
    specular_color_blended().assign(mix(vec3(0.04), diffuse_color().rgb(), metalness()));
    specular_f90().assign(1);
    diffuse_contribution().assign(diffuse_color().rgb() * (1 - metalness()));
}

/// What a draw's shaders use of the scene.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Around {
    pub shadows: bool,
    pub environment: bool,
    /// Which one lies over it.
    pub veil: Option<usize>,
}

fn color(material: &Material, shared: &Shared, context: &BuildContext, around: Around, veil: Option<Veil>) -> Node {
    func(|| {
        cut_out(material.mask_node);
        diffuse(material, context);
        let mut light = diffuse_color().rgb();
        if material.shading != Shading::Basic {
            let map = around.shadows.then_some(shared.shadow_map);
            let gathers = around.environment && material.shading != Shading::Lambert;
            let around = gathers.then_some((shared.environment, shared.environment_intensity));
            let ao = material.ambient_occlusion_node;
            let normal = material.normal_node.unwrap_or(normal_view_geometry());
            if material.shading == Shading::Standard {
                standard(material, context);
                normal_view().assign(normal);
                let shines = material.output_node.is_some();
                light = lit_surface(&shared.lights, shared.dfg, map, around, ao, shines);
            } else {
                normal_view().assign(normal);
                if material.output_node.is_some() {
                    direct_specular().assign(vec3(0));
                }
                light = matt_surface(&shared.lights, map, around, ao);
            }
        }
        if material.emissive_node.is_some() || material.shading != Shading::Basic {
            light = light + material.emissive_node.map_or(material_emissive(), vec3);
        }
        if let Some(own) = material.output_node {
            outgoing_light().assign(light);
            light = vec3(own);
        }
        output().assign(vec4((light, diffuse_color().w())).max(0));
        let display = !context.render_target && !material.encoded;
        let mut shown = output().rgb();
        if display {
            if material.tone_mapped {
                shown = aces_filmic_tone_mapping(shown, tone_mapping_exposure());
            }
            shown = srgb_transfer_oetf(shown);
        }
        if material.fog {
            let haze = if display { srgb_transfer_oetf(shared.fog_color) } else { shared.fog_color };
            let fog = shared.fog;
            let thick = select(
                fog.y().greater_than(fog.x()),
                range_fog_factor(fog.x(), fog.y().max(fog.x() + 1e-6)),
                density_fog_factor(fog.z()),
            );
            shown = mix(shown, haze, thick);
        }
        if let Some(veil) = veil.filter(|_| material.blending != Blending::Multiply) {
            shown = (veil.0)(shown, matches!(material.blending, Blending::Additive | Blending::Premultiplied));
        }
        vec4((shown, output().w()))
    })
}

/// Instance matrices, then the material's own statements.
fn setup(material: &Material, context: &BuildContext) -> Option<Node> {
    if !context.attributes.contains("instanceRow0") {
        return material.position_node;
    }
    Some(steps(|| {
        let m = instance_matrix();
        normal_local().assign(transform_normal(normal_local(), m));
        position_local().assign((m * vec4((position_local(), 1))).xyz());
        if let Some(own) = material.position_node {
            own.run();
        }
    }))
}

pub(crate) fn color_program(
    material: &Material,
    shared: &Shared,
    context: &BuildContext,
    around: Around,
    veil: Option<Veil>,
) -> Program {
    Render {
        context,
        setup: setup(material, context),
        position: material.vertex_node.unwrap_or(model_view_projection()),
        outputs: &[color(material, shared, context, around, veil)],
        depth: material.depth_node,
        fragment: None,
    }
    .build()
}

/// Depth alone, for a shadow map. Only cut-out materials need a fragment.
pub(crate) fn depth_program(material: &Material, context: &BuildContext) -> Program {
    let mask = material.mask_node.filter(|_| !material.whole_shadow);
    let cut = material.alpha_test || mask.is_some();
    Render {
        context,
        setup: setup(material, context),
        position: model_view_projection(),
        outputs: &[],
        depth: None,
        fragment: cut.then(|| {
            steps(|| {
                cut_out(mask);
                diffuse(material, context);
            })
        }),
    }
    .build()
}
