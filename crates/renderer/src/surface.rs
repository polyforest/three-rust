//! What NodeMaterial and MeshStandardNodeMaterial do to build a material's shaders.

use crate::{
    Material, Shading,
    lighting::{LightUniforms, lit_surface},
};
use three_tsl::*;

/// The nodes every material shares.
pub(crate) struct Shared {
    pub lights: LightUniforms,
    pub dfg: TextureRef,
    pub shadow_map: TextureRef,
    pub fog_color: Node,
    /// Where fog starts and where it is complete. It is off while both are 0.
    pub fog_range: Node,
}

fn diffuse(material: &Material, context: &BuildContext) {
    if let Some(mask) = material.mask_node {
        when(!mask, discard);
    }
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

fn color(material: &Material, shared: &Shared, context: &BuildContext, shadows: bool) -> Node {
    func(|| {
        diffuse(material, context);
        let mut light = diffuse_color().rgb();
        if material.shading == Shading::Standard {
            standard(material, context);
            normal_view().assign(material.normal_node.unwrap_or(normal_view_geometry()));
            let map = shadows.then_some(shared.shadow_map);
            light = lit_surface(&shared.lights, shared.dfg, map, material.ambient_occlusion_node);
        }
        if material.emissive_node.is_some() || material.shading == Shading::Standard {
            light = light + material.emissive_node.map_or(material_emissive(), vec3);
        }
        output().assign(vec4((light, diffuse_color().w())).max(0));
        let display = !context.render_target;
        let mut shown = output().rgb();
        if display {
            if material.tone_mapped {
                shown = aces_filmic_tone_mapping(shown, tone_mapping_exposure());
            }
            shown = srgb_transfer_oetf(shown);
        }
        if material.fog {
            let haze = if display { srgb_transfer_oetf(shared.fog_color) } else { shared.fog_color };
            let range = shared.fog_range;
            let thick = select(
                range.y().greater_than(range.x()),
                range_fog_factor(range.x(), range.y().max(range.x() + 1e-6)),
                0,
            );
            shown = mix(shown, haze, thick);
        }
        vec4((shown, output().w()))
    })
}

pub(crate) fn color_program(material: &Material, shared: &Shared, context: &BuildContext, shadows: bool) -> Program {
    Render {
        context,
        setup: material.position_node,
        position: material.vertex_node.unwrap_or(model_view_projection()),
        outputs: &[color(material, shared, context, shadows)],
        fragment: None,
    }
    .build()
}

/// Depth alone, for a shadow map. Only cut-out materials need a fragment.
pub(crate) fn depth_program(material: &Material, context: &BuildContext) -> Program {
    let cut = material.alpha_test || material.mask_node.is_some();
    Render {
        context,
        setup: material.position_node,
        position: model_view_projection(),
        outputs: &[],
        fragment: cut.then(|| steps(|| diffuse(material, context))),
    }
    .build()
}
