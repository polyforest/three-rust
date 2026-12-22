//! Every shader here must pass naga's validator, as it would on a device.
use three_tsl::*;

fn validate(program: &Program) {
    let module = naga::front::wgsl::parse_str(&program.wgsl)
        .unwrap_or_else(|e| panic!("{}\n{}", e.emit_to_string(&program.wgsl), program.wgsl));
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    if let Err(e) = validator.validate(&module) {
        panic!("{}\n{}", e.emit_to_string(&program.wgsl), program.wgsl);
    }
}

fn draw(color: Node) -> Program {
    let program = Render {
        context: &BuildContext::default(),
        setup: None,
        position: model_view_projection(),
        outputs: &[color],
        depth: None,
        fragment: None,
    }
    .build();
    validate(&program);
    program
}

/// The game's sky (`skyMaterial` in stage.ts), abridged.
#[test]
fn the_sky() {
    let cloud = TextureRef::new(TextureKind::D2);
    let (clock, storm, night) = (render_uniform(0.0), uniform(0.0), uniform(0.0));
    let (top, horizon, sun) = (uniform([0.1, 0.3, 0.6]), uniform([0.8, 0.6, 0.4]), uniform([0.0, 1.0, 0.0]));
    let turn = |p: Node| vec2((p.x() * 0.8 - p.y() * 0.6, p.x() * 0.6 + p.y() * 0.8));
    let program = draw(func(|| {
        let d = position_local().normalize();
        let h = d.y();
        let col = mix(horizon, top, smoothstep(0, 0.6, h).pow(0.7)).to_var();
        let wind = vec2((0.00075, 0.000375)) * clock;
        let p = d.xz() * (0.3125 / max(h + 0.14, 0.13)) + wind;
        let curl = texture(cloud, turn(p * 0.73 - wind * 0.15)).yz() - 0.5;
        let matter = texture(cloud, p + curl * 0.085).r();
        let cover = smoothstep(0.51 - storm * 0.34, 0.72 - storm * 0.29, matter);
        col.assign(mix(col, horizon * matter, cover));
        let tile = d.xz() / max(0.12, h) * 190;
        let star = step(0.995, fract(sin(dot(floor(tile), vec2((73.17, 27.11)))) * 43758.5));
        col.add_assign(night * star);
        col.add_assign(vec3((1, 0.85, 0.6)) * max(dot(d, sun), 0).pow(600));
        vec4((col, 1))
    }));
    assert_eq!(program.attributes.iter().map(|a| a.name).collect::<Vec<_>>(), ["position"]);
    assert_eq!(program.bindings.len(), 2);
    // Wind is shared, and worked out once.
    assert_eq!(program.wgsl.matches("0.00075").count(), 1);
}

#[test]
fn a_value_first_used_in_a_branch_is_there_after_it() {
    let shared = uv().x().sin();
    let program = draw(func(|| {
        let c = float(0).to_var();
        when(uv().y().greater_than(0.5), || c.add_assign(shared)).otherwise(|| c.sub_assign(shared));
        c.add_assign(shared * shared);
        vec4((vec3(c), 1))
    }));
    assert_eq!(program.wgsl.matches("sin(").count(), 3);
}

#[test]
fn variables_read_as_they_are_when_used() {
    let program = draw(func(|| {
        let c = vec3(1).to_var();
        c.xz().assign(uv());
        repeat(4, |i| {
            when(i.equal(2), stop);
            c.y().mul_assign(float(i) + 1);
        });
        vec4((c, 1))
    }));
    assert!(program.wgsl.contains("for (var"));
}

/// Names are numbered, and `i32` is a type.
#[test]
fn a_loop_can_come_after_any_number_of_variables() {
    for count in 0..70 {
        draw(func(|| {
            let sum = float(0).to_var();
            for i in 0..count {
                sum.add_assign((uv().x() + i as f32).to_var());
            }
            repeat(4, |i| sum.add_assign(float(i)));
            vec4((vec3(sum), 1))
        }));
    }
}

#[test]
fn a_material_leaves_values_for_its_later_nodes() {
    // Outside func(): a variable of the whole stage.
    let rough = float(0.5).to_var();
    let color = func(|| {
        rough.assign(uv().x());
        vec3(1)
    });
    draw(func(|| {
        let c = color.to_var();
        vec4((c * rough, 1))
    }));
}

#[test]
fn instances_and_normals() {
    let axes = ["partX", "partY", "partZ", "partW"].map(|name| attribute(name, Ty::VEC4));
    let place = steps(|| {
        let basis = mat4((axes[0], axes[1], axes[2], axes[3]));
        normal_local().assign(transform_normal(normal_local(), basis));
        position_local().assign((basis * vec4((position_local(), 1))).xyz());
    });
    let tangents = TextureRef::new(TextureKind::D2);
    let context = BuildContext { double_sided: true, ..Default::default() };
    let program = Render {
        depth: None,
        context: &context,
        setup: Some(place),
        position: model_view_projection(),
        outputs: &[func(|| {
            normal_view().assign(perturb_normal(texture(tangents, uv()).xyz() * 2 - 1, uv()));
            let lit = aces_filmic_tone_mapping(normal_world() * material_color(), tone_mapping_exposure());
            vec4((srgb_transfer_oetf(lit), 1))
        })],
        fragment: None,
    }
    .build();
    validate(&program);
    assert_eq!(program.attributes.len(), 7);
    // Placed before anything reads where the vertex is.
    let clip = program.wgsl.find("out.clip").unwrap();
    assert!(program.wgsl.rfind("positionLocal = ").unwrap() < clip);
}

#[test]
fn shadow_maps_and_array_textures() {
    let shadow = TextureRef::new(TextureKind::Shadow);
    let layers = TextureRef::new(TextureKind::D2Array);
    draw(texture(layers, uv()).layer(1).level(2) * texture(shadow, uv()).compare(0.5));
    // A caster with holes, drawn for depth alone.
    let holes = steps(|| {
        when(uv().x().less_than(0.5), discard);
    });
    let program = Render {
        context: &BuildContext::default(),
        setup: None,
        position: model_view_projection(),
        outputs: &[],
        depth: None,
        fragment: Some(holes),
    }
    .build();
    validate(&program);
    assert!(program.has_fragment);
}

#[test]
fn wgsl_functions_declare_what_they_include() {
    const HALF: WgslFn = wgsl_fn("half_of", Ty::FLOAT, "fn half_of(x: f32) -> f32 { return x * 0.5; }", &[]);
    const QUARTER: WgslFn =
        wgsl_fn("quarter_of", Ty::FLOAT, "fn quarter_of(x: f32) -> f32 { return half_of(half_of(x)); }", &[HALF]);
    let x = uv().x();
    let program = draw(vec4(QUARTER.call(&[x]) + HALF.call(&[x])));
    assert_eq!(program.wgsl.matches("fn half_of").count(), 1);
}

#[test]
fn compute_writes_storage() {
    let waves = StorageRef::new(Ty::VEC4, 1024);
    let seed = StorageRef::new(Ty::VEC4, 1024);
    let image = TextureRef::new(TextureKind::StorageArray);
    let i = global_id().x();
    let kernel = steps(|| {
        waves.element(i).assign(seed.element(i) * 2);
        workgroup_barrier();
        texture_store(image, global_id().xy(), 0, waves.element(i));
    });
    let program = Compute { context: &BuildContext::default(), kernel, workgroup_size: [64, 1, 1] }.build();
    validate(&program);
    let writable = program.bindings.iter().filter(|b| matches!(b.kind, BindingKind::Storage { writable: true, .. }));
    assert_eq!(writable.count(), 1);
}

#[test]
fn uniforms_are_laid_out_as_wgsl_lays_them_out() {
    let (a, b, c, d) = (uniform(1.0), uniform([1.0; 3]), uniform(2.0), uniform([1.0; 2]));
    let lights = uniform_array(8);
    let program = draw(vec4((b * a * c, d.x())) + lights.element(3));
    let offset = |n: Node| program.object.slots.iter().find(|s| s.uniform.id() == n.as_uniform().id()).unwrap().offset;
    let module = naga::front::wgsl::parse_str(&program.wgsl).unwrap();
    let own = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Uniforms_object")).unwrap().1;
    let naga::TypeInner::Struct { members, span } = &own.inner else { panic!() };
    for node in [a, b, c, d] {
        let name = format!("u{}", node.as_uniform().id());
        assert_eq!(members.iter().find(|m| m.name.as_ref() == Some(&name)).unwrap().offset, offset(node));
    }
    assert_eq!(*span, program.object.size);
}
