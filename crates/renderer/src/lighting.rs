//! MeshStandardMaterial's lighting from three.js r186, without its optional layers.

use crate::{
    material::direct_specular,
    prefilter::{look_up, look_up_diffuse},
};
use three_core::{Light, Mat4, Vec3};
use three_tsl::*;

/// Lights besides the shadowed sun and the hemisphere.
pub const MAX_LIGHTS: u32 = 64;
const STRIDE: u32 = 4;

pub(crate) struct LightUniforms {
    /// Towards the light, in view space.
    pub sun_direction: Node,
    pub sun_color: Node,
    pub sky: Node,
    pub ground: Node,
    pub count: Node,
    pub pool: UniformRef,
    pub shadow_matrix: Node,
    /// Bias, normal bias, radius in texture coordinates, intensity.
    pub shadow: Node,
}

impl LightUniforms {
    pub fn new() -> Self {
        Self {
            sun_direction: render_uniform([0.0, 1.0, 0.0]),
            sun_color: render_uniform([0.0; 3]),
            sky: render_uniform([0.0; 3]),
            ground: render_uniform([0.0; 3]),
            count: render_uniform(0.0),
            pool: uniform_array(MAX_LIGHTS * STRIDE),
            shadow_matrix: render_uniform([0.0; 16]),
            shadow: render_uniform([0.0; 4]),
        }
    }

    /// Sets the uniforms for a frame. The first directional light is the sun, the only one with a
    /// shadow; its place, target and shadow are returned if it casts one.
    pub fn set(&self, lights: &[(Light, Mat4)], view: &Mat4) -> Option<(Vec3, Vec3, three_core::Shadow)> {
        let (mut sun, mut sky, mut ground) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        let mut casts = None;
        let mut has_sun = false;
        let mut pool = vec![0.0f32; (MAX_LIGHTS * STRIDE * 4) as usize];
        let mut count = 0;
        let mut add = |position: Vec3, distance: f32, color: [f32; 3], decay: f32, cone: [f32; 4], rim: [f32; 2]| {
            if count == MAX_LIGHTS as usize {
                return log::warn!("only {MAX_LIGHTS} lights are drawn");
            }
            let own = &mut pool[count * STRIDE as usize * 4..];
            own[..3].copy_from_slice(&position.to_array());
            own[3] = distance;
            own[4..7].copy_from_slice(&color);
            own[7] = decay;
            own[8..12].copy_from_slice(&cone);
            own[12..14].copy_from_slice(&rim);
            count += 1;
        };
        for (light, world) in lights {
            let at = world.w_axis.truncate();
            let towards = |target: Vec3| view.transform_vector3(at - target).normalize_or(Vec3::Y);
            match *light {
                Light::Directional { color, intensity, target, shadow } if !has_sun => {
                    has_sun = true;
                    sun = color.scaled(intensity).to_array();
                    self.sun_direction.as_uniform().set(&towards(target).to_array());
                    casts = shadow.map(|shadow| (at, target, shadow));
                }
                Light::Directional { color, intensity, target, .. } => {
                    // A kind of its own: its place is the way to it.
                    add(towards(target), -1.0, color.scaled(intensity).to_array(), 0.0, [0.0; 4], [0.0; 2]);
                }
                Light::Hemisphere { sky: up, ground: down, intensity } => {
                    for (sum, own) in [(&mut sky, up), (&mut ground, down)] {
                        let own = own.scaled(intensity).to_array();
                        sum.iter_mut().zip(own).for_each(|(sum, own)| *sum += own);
                    }
                }
                Light::Point { color, intensity, distance, decay } => add(
                    view.transform_point3(at),
                    distance,
                    color.scaled(intensity).to_array(),
                    decay,
                    [0.0; 4],
                    [0.0; 2],
                ),
                Light::Spot { color, intensity, distance, decay, angle, penumbra, target } => {
                    let d = towards(target);
                    add(
                        view.transform_point3(at),
                        distance,
                        color.scaled(intensity).to_array(),
                        decay,
                        [d.x, d.y, d.z, angle.cos()],
                        [(angle * (1.0 - penumbra)).cos(), 1.0],
                    );
                }
            }
        }
        self.sun_color.as_uniform().set(&sun);
        self.sky.as_uniform().set(&sky);
        self.ground.as_uniform().set(&ground);
        self.count.as_uniform().set(&[count as f32]);
        self.pool.set(&pool);
        casts
    }
}

const DIRECT: WgslFn = wgsl_fn(
    "direct_surface",
    Ty::MAT3,
    "fn direct_surface(l: vec3f, light: vec3f, n: vec3f, v: vec3f, base: vec3f, specular: vec3f, f0: vec3f,
    f90: f32, roughness: f32, compensation: vec3f) -> mat3x3f {
  let nl = saturate(dot(n, l));
  let nv = saturate(dot(n, v));
  let h = normalize(l + v);
  let nh = saturate(dot(n, h));
  let vh = saturate(dot(v, h));
  let incoming = nl * light;
  let fresnel = exp2((vh * -5.55473 - 6.98316) * vh);
  let dielectric = specular * (1.0 - fresnel) + f90 * fresnel;
  let blended = f0 * (1.0 - fresnel) + fresnel;
  let a = roughness * roughness;
  let a2 = a * a;
  let vis = 0.5 / max(nl * sqrt(a2 + (1.0 - a2) * (nv * nv)) + nv * sqrt(a2 + (1.0 - a2) * (nl * nl)), 0.000001);
  let denom = 1.0 - nh * nh * (1.0 - a2);
  let distribution = (a2 / (denom * denom)) * 0.3183098861837907;
  return mat3x3f(incoming * (base * 0.3183098861837907) * (1.0 - dielectric),
    incoming * (blended * vis * distribution) * compensation, vec3f(0));
}",
    &[],
);

// Attenuation as three.js has it: `distance` cuts a light off, `decay` is how it fades.
const REACH: WgslFn = wgsl_fn(
    "light_reach",
    Ty::VEC4,
    "fn light_reach(place: vec4f, decay: f32, cone: vec4f, rim: vec2f, view: vec3f) -> vec4f {
  if (place.w < 0.0) { return vec4f(place.xyz, 1.0); }
  let delta = place.xyz - view;
  let len = length(delta);
  let dir = delta / max(len, 0.000001);
  var falloff = 1.0 / max(pow(len, decay), 0.01);
  if (place.w > 0.0) {
    let f = len / place.w;
    let edge = saturate(1.0 - f * f * f * f);
    falloff *= edge * edge;
  }
  if (rim.y > 0.0) { falloff *= smoothstep(cone.w, rim.x, dot(dir, cone.xyz)); }
  return vec4f(dir, falloff);
}",
    &[],
);

const INDIRECT: WgslFn = wgsl_fn(
    "indirect_surface",
    Ty::MAT3,
    "fn indirect_surface(n: vec3f, v: vec3f, r: f32, ao: f32, ambient: vec3f, irradiance: vec3f, radiance: vec3f,
    base: vec3f, diffuse: vec3f, specular: vec3f, f90: f32, metal: f32, dfg: vec2f) -> mat3x3f {
  let singleD = specular * dfg.x + f90 * dfg.y;
  let singleM = diffuse * dfg.x + f90 * dfg.y;
  let lost = 1.0 - (dfg.x + dfg.y);
  let avgD = specular + (1.0 - specular) * 0.047619;
  let avgM = diffuse + (1.0 - diffuse) * 0.047619;
  let multiD = (singleD * avgD / (1.0 - lost * avgD)) * lost;
  let multiM = (singleM * avgM / (1.0 - lost * avgM)) * lost;
  let weight = 1.0 - (singleD + multiD);
  let cosine = irradiance * 0.3183098861837907;
  let reflection = radiance * mix(singleD, singleM, metal) + mix(multiD, multiM, metal) * cosine;
  let occ = saturate(ao - (1.0 - pow(saturate(dot(n, v)) + ao, exp2(-(1.0 - r * -16.0)))));
  let soft = ambient * (base * 0.3183098861837907) * weight;
  return mat3x3f((soft + (base * weight) * cosine) * ao, reflection * occ, vec3f(0));
}",
    &[],
);

/// How much of the sun reaches the fragment: three.js's PCF, five taps on a turned disk.
fn sunlight(lights: &LightUniforms, map: TextureRef) -> Node {
    func(|| {
        let settings = lights.shadow;
        let from = position_world() + normal_world() * settings.y();
        let clip = lights.shadow_matrix * vec4((from, 1));
        let at = (clip.xyz() / clip.w()).to_var();
        let place = vec2((at.x(), 1 - at.y())).to_var();
        let depth = at.z() + settings.x();
        let noise = fract(52.9829189 * fract(dot(screen_coordinate(), vec2((0.06711056, 0.00583715)))));
        let phi = (noise * std::f32::consts::TAU).to_var();
        let lit = float(0).to_var();
        for i in 0..5 {
            let theta = phi + i as f32 * 2.399_963_1;
            let offset = vec2((theta.cos(), theta.sin())) * ((i as f32 + 0.5) / 5.0).sqrt();
            lit.add_assign(texture(map, place + offset * settings.z()).compare(depth));
        }
        let inside =
            place.greater_than_equal(0).all().and(place.less_than_equal(1).all()).and(depth.less_than_equal(1));
        mix(1, select(inside, lit / 5, 1), settings.w())
    })
}

/// Adds up the sun and every lamp that reaches the fragment, by the way to it and its colour there.
fn each_light(lights: &LightUniforms, shadow: Option<TextureRef>, add: impl Fn(Node, Node)) {
    let sun = match shadow {
        Some(map) => lights.sun_color * sunlight(lights, map),
        None => lights.sun_color,
    };
    add(lights.sun_direction, sun);
    repeat(int(lights.count), |i| {
        let entry = |k: i32| lights.pool.element(i * STRIDE as i32 + k);
        let color = entry(1).to_var();
        let reach = REACH.call(&[entry(0), color.w(), entry(2), entry(3).xy(), position_view()]).to_var();
        when(reach.w().greater_than(0), || add(reach.xyz(), color.xyz() * reach.w()));
    });
}

/// Vertical in world space, as three.js's hemisphere light is by default.
fn ambient(lights: &LightUniforms) -> Node {
    mix(lights.ground, lights.sky, normal_world().y() * 0.5 + 0.5)
}

/// Light leaving a surface that scatters it evenly.
pub(crate) fn matt_surface(
    lights: &LightUniforms,
    shadow: Option<TextureRef>,
    around: Option<(TextureRef, Node)>,
    ao: Option<Node>,
) -> Node {
    func(|| {
        let total = vec3(0).to_var();
        each_light(lights, shadow, |way, color| total.add_assign(color * dot(normal_view(), way).saturate()));
        let mut soft = ambient(lights);
        if let Some((map, intensity)) = around {
            soft = soft + look_up_diffuse(map, normal_world()) * intensity * std::f32::consts::PI;
        }
        (total + soft * ao.map_or(float(1), float)) * diffuse_color().rgb() / std::f32::consts::PI
    })
}

/// Light leaving the surface that a material's properties describe. `shines` keeps its
/// [`direct_specular`] apart too.
pub(crate) fn lit_surface(
    lights: &LightUniforms,
    dfg: TextureRef,
    shadow: Option<TextureRef>,
    around: Option<(TextureRef, Node)>,
    ao: Option<Node>,
    shines: bool,
) -> Node {
    func(|| {
        let (n, v) = (normal_view(), position_view_direction());
        let table = texture(dfg, vec2((roughness(), dot(n, v).saturate()))).level(0).xy().to_var();
        let compensation = (specular_color_blended() * (1 / (table.x() + table.y()) - 1) + 1).to_var();
        let direct = |l: Node, color: Node| {
            DIRECT.call(&[
                l,
                color,
                n,
                v,
                diffuse_contribution(),
                specular_color(),
                specular_color_blended(),
                specular_f90(),
                roughness(),
                compensation,
            ])
        };
        let total = vec3(0).to_var();
        if shines {
            direct_specular().assign(vec3(0));
        }
        let add = |pair: Node| {
            total.add_assign(pair.element(0) + pair.element(1));
            if shines {
                direct_specular().add_assign(pair.element(1));
            }
        };
        each_light(lights, shadow, |way, color| {
            let pair = direct(way, color).to_var();
            add(pair);
        });
        let ambient = ambient(lights);
        let (irradiance, radiance) = match around {
            Some((map, intensity)) => {
                let r = roughness();
                // Rough surfaces gather light from nearer their normal.
                let bent = mix(-v - n * (2 * dot(n, -v)), n, r * r * r * r);
                let to = normalize((camera_world_matrix() * vec4((normalize(bent), 0))).xyz());
                let diffuse = look_up_diffuse(map, normal_world()) * std::f32::consts::PI;
                (diffuse * intensity, look_up(map, to, r) * intensity)
            }
            None => (vec3(0), vec3(0)),
        };
        let around = INDIRECT
            .call(&[
                n,
                v,
                roughness(),
                ao.map_or(float(1), float),
                ambient,
                irradiance,
                radiance,
                diffuse_contribution(),
                diffuse_color().rgb(),
                specular_color(),
                specular_f90(),
                metalness(),
                table,
            ])
            .to_var();
        total + around.element(0) + around.element(1)
    })
}
