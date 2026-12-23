//! Draws on the machine's real GPU and reads the pixels back.
use std::{f32::consts::PI, sync::Arc};
use three_core::*;
use three_renderer::*;
use three_tsl as tsl;
use webgpu::*;

const SIZE: u32 = 512;

struct Stage {
    device: GpuDevice,
    renderer: Renderer,
    canvas: GpuCanvasContext,
}

impl Stage {
    fn new() -> Self {
        let device = pollster::block_on(async {
            let adapter = Gpu::new().request_adapter(&Default::default()).await.expect("an adapter");
            adapter.request_device(&Default::default()).await.expect("a device")
        });
        device.on_uncaptured_error(|error| panic!("{error}"));
        let format = GpuTextureFormat::Rgba8Unorm;
        let mut canvas = GpuCanvasContext::offscreen();
        canvas.configure(&device, CanvasConfiguration::new(format, SIZE, SIZE));
        let renderer = Renderer::new(&device, RendererOptions { format, samples: 4 });
        Self { device, renderer, canvas }
    }

    fn draw(&mut self, scene: &mut Scene<Arc<Material>>, camera: &Camera, around: &Environment) -> (Image, FrameStats) {
        let texture = self.canvas.get_current_texture().unwrap();
        let view = texture.create_view(&Default::default());
        let target = Target { view: &view, width: SIZE, height: SIZE, linear: false };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let stats = loop {
            let stats = self.renderer.render(scene, camera, around, target);
            if stats.compiling == 0 {
                break stats;
            }
            assert!(std::time::Instant::now() < deadline, "shaders never finished compiling");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        let copy = self.device.create_buffer(&GpuBufferDescriptor {
            label: None,
            size: (SIZE * SIZE * 4) as u64,
            usage: GpuBufferUsage::MAP_READ | GpuBufferUsage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(None);
        let layout = GpuTexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 4), rows_per_image: None };
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            GpuTexelCopyBufferInfo { buffer: &copy, layout },
            texture.size(),
        );
        self.device.queue.submit([encoder.finish()]);
        let bytes = self.device.read_buffer(&copy);
        self.device.wait_idle().unwrap();
        (Image(bytes.try_take().unwrap().unwrap()), stats)
    }
}

struct Image(Vec<u8>);
impl Image {
    /// From −1 to 1 across and up, as in clip space.
    fn at(&self, x: f32, y: f32) -> [i32; 3] {
        let place = |v: f32| ((v * 0.5 + 0.5) * (SIZE - 1) as f32).round() as usize;
        let i = (place(-y) * SIZE as usize + place(x)) * 4;
        [0, 1, 2].map(|c| self.0[i + c] as i32)
    }
    /// Against what three.js drew, from a fraction of the way down. Edges differ a little: three.js blends them
    /// before the tone curve. The background isn't compared, as three.js tone maps it.
    fn compare_with_three(&self, theirs: &[u8], from: f32) {
        let mut reader = png::Decoder::new(std::io::Cursor::new(theirs)).read_info().unwrap();
        let mut theirs = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut theirs).unwrap();
        assert_eq!((info.width, info.height), (SIZE, SIZE));
        let step = info.color_type.samples();
        let (mut off, mut total, mut count) = (0, 0u64, 0);
        for i in (SIZE as f32 * from) as usize * SIZE as usize..(SIZE * SIZE) as usize {
            let worst = (0..3).map(|c| self.0[i * 4 + c].abs_diff(theirs[i * step + c])).max().unwrap();
            total += worst as u64;
            off += (worst > 8) as u32;
            count += 1;
        }
        let (mean, off) = (total as f64 / count as f64, off as f64 / count as f64);
        println!("mean difference {mean:.3} of 255, {:.2}% of pixels off by more than 8", off * 100.0);
        assert!(mean < 1.0 && off < 0.015, "not what three.js draws");
    }
    fn save(&self, name: &str) {
        let Ok(folder) = std::env::var("SAVE_IMAGES") else { return };
        let file = std::fs::File::create(format!("{folder}/{name}.png")).unwrap();
        let mut encoder = png::Encoder::new(file, SIZE, SIZE);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header().unwrap().write_image_data(&self.0).unwrap();
    }
}

fn camera(eye: Vec3, target: Vec3) -> Camera {
    Camera::looking_at(Projection::Perspective { fov: 45.0, aspect: 1.0, near: 0.1, far: 200.0 }, eye, target)
}

#[test]
fn a_flat_colour_comes_out_as_given() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let material = Material::basic(Color::hex(0x5d8fc4)).with(|m| m.tone_mapped = false);
    scene.add(Object::mesh(Arc::new(Geometry::plane(Vec2::splat(1.0), [1, 1])), Arc::new(material)));
    let around = Environment { background: Color::hex(0x204060), ..Default::default() };
    let eye = camera(Vec3::Z * 3.0, Vec3::ZERO);
    let (image, stats) = stage.draw(&mut scene, &eye, &around);
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1);
    assert!(near(image.at(0.0, 0.0), [0x5d, 0x8f, 0xc4]), "{:?}", image.at(0.0, 0.0));
    assert!(near(image.at(0.9, 0.9), [0x20, 0x40, 0x60]), "{:?}", image.at(0.9, 0.9));
    assert_eq!((stats.draws, stats.triangles), (1, 2));
    let (image, _) = stage.draw(&mut scene, &eye, &Environment { background_opacity: 0.0, ..around });
    let corners = [image.0[..4].to_vec(), image.0[image.0.len() / 2 + SIZE as usize * 2..][..4].to_vec()];
    assert_eq!(corners, [vec![0; 4], vec![0x5d, 0x8f, 0xc4, 255]], "only what is drawn covers");
}

#[test]
fn like_materials_share_their_shaders() {
    let mut stage = Stage::new();
    let camera = camera(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO);
    let geometry = Arc::new(Geometry::cuboid(Vec3::ONE));
    let mut scene = Scene::new();
    let add = |scene: &mut Scene<Arc<Material>>, color, x| {
        let material = Arc::new(Material::basic(Color::hex(color)).with(|m| m.tone_mapped = false));
        scene.add(Object::mesh(geometry.clone(), material).at(Vec3::new(x, 0.0, 0.0)));
    };
    add(&mut scene, 0xff0000, -0.7);
    let around = Environment::default();
    stage.draw(&mut scene, &camera, &around);
    add(&mut scene, 0x0000ff, 0.7);
    let target = Texture::target(stage.renderer.device(), "once", [8, 8], GpuTextureFormat::Rgba8Unorm);
    let own = Target { view: &target.view, width: 8, height: 8, linear: false };
    assert_eq!(stage.renderer.render(&mut scene, &camera, &around, own).compiling, 0);
    let (image, _) = stage.draw(&mut scene, &camera, &around);
    assert_eq!((image.at(-0.6, 0.0), image.at(0.6, 0.0)), ([255, 0, 0], [0, 0, 255]));
}

#[test]
fn a_matt_surface_shows_only_what_lights_give_it() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let matt = Material::standard(Color::hex(0x5d8fc4), 0.3, 0.0).with(|m| {
        (m.shading, m.tone_mapped) = (Shading::Lambert, false);
    });
    scene.add(Object::mesh(Arc::new(Geometry::plane(Vec2::splat(1.0), [1, 1])), Arc::new(matt)));
    let sun = Light::Directional { color: Color::WHITE, intensity: PI, target: Vec3::ZERO, shadow: None };
    scene.add(Object::light(sun).at(Vec3::Z * 5.0));
    let (image, _) = stage.draw(&mut scene, &camera(Vec3::Z * 3.0, Vec3::ZERO), &Environment::default());
    let off = image.at(0.0, 0.0).iter().zip([0x5d, 0x8f, 0xc4]).map(|(a, b)| (a - b).abs()).max();
    assert!(off <= Some(1), "{:?}", image.at(0.0, 0.0));
}

#[test]
fn flat_shading_lights_faces() {
    let mut stage = Stage::new();
    let smooth = Geometry::sphere(1.0, 8, 6);
    let mut draw = |geometry: Geometry, flat| {
        let mut scene = Scene::new();
        let material = Material::standard(Color::WHITE, 0.8, 0.0).with(|m| m.flat_shading = flat);
        scene.add(Object::mesh(Arc::new(geometry), Arc::new(material)));
        let sun = Light::Directional { color: Color::WHITE, intensity: 2.0, target: Vec3::ZERO, shadow: None };
        scene.add(Object::light(sun).at(Vec3::new(3.0, 4.0, 5.0)));
        let eye = camera(Vec3::new(0.4, 0.8, 3.0), Vec3::ZERO);
        stage.draw(&mut scene, &eye, &Environment::default()).0
    };
    let [round, flat, faces] =
        [draw(smooth.clone(), false), draw(smooth.clone(), true), draw(smooth.loose().with_normals(), false)];
    // Inside a face the picture is even. Along edges a face's slope is a guess from the pixels round it.
    let across = SIZE as usize * 4;
    let inside = |i: usize| {
        [4, 8, across - 4, across, across + 4, across * 2].iter().all(|d| {
            let near =
                |j: Option<usize>| j.and_then(|j| faces.0.get(j)).is_some_and(|own| own.abs_diff(faces.0[i]) < 3);
            near(i.checked_sub(*d)) && near(Some(i + d))
        })
    };
    let off = |a: &Image| (0..a.0.len()).filter(|i| inside(*i) && a.0[*i].abs_diff(faces.0[*i]) > 3).count();
    // An edge between faces of nearly one shade can't be told from their insides.
    assert!(off(&flat) < 200, "{} differ", off(&flat));
    assert!(off(&round) > 20_000);
}

#[test]
fn a_lit_scene_with_shadows_instances_and_fog() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let sun = Vec3::new(6.0, 10.0, 4.0);
    let shadow = Shadow {
        map_size: [2048, 2048],
        camera: Projection::Orthographic { left: -8.0, right: 8.0, top: 8.0, bottom: -8.0, near: 0.5, far: 40.0 },
        bias: -0.0005,
        normal_bias: 0.02,
        radius: 2.0,
        intensity: 1.0,
    };
    let light =
        Light::Directional { color: Color::hex(0xfff0d6), intensity: 3.2, target: Vec3::ZERO, shadow: Some(shadow) };
    scene.add(Object::light(light).at(sun));
    let sky = Light::Hemisphere { sky: Color::hex(0xbcd3ea), ground: Color::hex(0x7a5a3e), intensity: 0.9 };
    scene.add(Object::light(sky));
    let lamp = Light::Point { color: Color::hex(0xff5020), intensity: 30.0, distance: 6.0, decay: 2.0 };
    scene.add(Object::light(lamp).at(Vec3::new(-2.6, 1.2, 1.8)));

    let ground = Object {
        rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        receive_shadow: true,
        ..Object::mesh(
            Arc::new(Geometry::plane(Vec2::splat(60.0), [1, 1])),
            Arc::new(Material::standard(Color::hex(0xc8b48c), 0.9, 0.0)),
        )
    };
    scene.add(ground);
    let solid = |geometry, material: Material, at| Object {
        cast_shadow: true,
        receive_shadow: true,
        ..Object::mesh(Arc::new(geometry), Arc::new(material)).at(at)
    };
    let ball = Material::standard(Color::hex(0xb03030), 0.25, 0.0);
    let ball = scene.add(solid(Geometry::sphere(1.0, 48, 32), ball, Vec3::new(0.0, 1.0, 0.0)));
    scene.add(solid(
        Geometry::torus(0.6, 0.25, 24, 48),
        Material::standard(Color::hex(0xd0a030), 0.35, 1.0),
        Vec3::new(2.4, 0.86, 0.6),
    ));

    // Posts placed by a matrix each, as the game places its parts.
    let columns = ["partX", "partY", "partZ", "partW"];
    let mut axes = [const { Vec::new() }; 4];
    for i in 0..12 {
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(0.4, 0.6 + i as f32 * 0.12, 0.4),
            Quat::from_rotation_y(i as f32 * 0.4),
            Vec3::new(i as f32 * 0.9 - 5.0, (0.6 + i as f32 * 0.12) / 2.0, -3.0),
        );
        for (axis, column) in axes.iter_mut().zip([m.x_axis, m.y_axis, m.z_axis, m.w_axis]) {
            axis.extend(column.to_array());
        }
    }
    let attributes = columns.into_iter().zip(axes).map(|(n, data)| (n, Attribute::new(AttributeData::F32(data), 4)));
    let place = tsl::steps(|| {
        let [x, y, z, w] = columns.map(|name| tsl::attribute(name, tsl::Ty::VEC4));
        let basis = tsl::mat4((x, y, z, w));
        tsl::normal_local().assign(tsl::transform_normal(tsl::normal_local(), basis));
        tsl::position_local().assign((basis * tsl::vec4((tsl::position_local(), 1))).xyz());
    });
    let posts = Material::standard(Color::hex(0x6080a0), 0.6, 0.0).with(|m| m.position_node = Some(place));
    scene.add(Object {
        instances: Some(Arc::new(Instances::new(12, attributes))),
        frustum_culled: false,
        ..solid(Geometry::cuboid(Vec3::ONE), posts, Vec3::ZERO)
    });

    let around = Environment {
        background: Color::hex(0xb8c8d8),
        fog: Some(Fog::Linear { color: Color::hex(0xb8c8d8), near: 12.0, far: 40.0 }),
        exposure: 1.05,
        ..Default::default()
    };
    let eye = camera(Vec3::new(0.5, 4.0, 9.0), Vec3::new(0.0, 0.8, 0.0));
    // Without fog, which mixes in after the tone curve here and before it in three.js.
    let (plain, _) = stage.draw(&mut scene, &eye, &Environment { fog: None, ..around.clone() });
    plain.save("plain");
    // Below the horizon.
    plain.compare_with_three(include_bytes!("reference.png"), 0.4);

    let (image, stats) = stage.draw(&mut scene, &eye, &around);
    image.save("lit");
    assert_eq!((stats.draws, stats.shadow_draws), (4, 3));

    // Follow a point of the ground to the screen, then take away what shades it.
    let screen = |p: Vec3| {
        let clip = eye.projection.matrix() * eye.world.inverse() * p.extend(1.0);
        (clip.x / clip.w, clip.y / clip.w)
    };
    let under = Vec3::Y - sun / sun.y; // Where the ray through the ball's middle lands.
    let bright = |c: [i32; 3]| c.iter().sum::<i32>();
    let (x, y) = screen(under - Vec3::new(0.35, 0.0, 0.0));
    let shaded = bright(image.at(x, y));
    scene.get_mut(ball).unwrap().cast_shadow = false;
    let (open, _) = stage.draw(&mut scene, &eye, &around);
    assert!(bright(open.at(x, y)) > shaded + 120, "{} against {shaded}", bright(open.at(x, y)));
    // Elsewhere nothing changes.
    let (x, y) = screen(Vec3::new(3.0, 0.0, 4.0));
    assert_eq!(image.at(x, y), open.at(x, y));
}

#[test]
fn a_room_reflected_in_metal_and_a_mirror() {
    let mut stage = Stage::new();
    let mut room = room_environment();
    let map = loop {
        match stage.renderer.prefilter(&mut room, 0.1, 100.0, 256) {
            Some(map) => break map,
            None => std::thread::sleep(std::time::Duration::from_millis(2)),
        }
    };
    let around = Environment { exposure: 1.05, map: Some(Arc::new(map)), map_intensity: 0.8, ..Default::default() };
    let checks: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let v = if (((i % 64) >> 3) ^ ((i / 64) >> 3)) & 1 == 1 { 200 } else { 40 };
            [v, v, v, 255]
        })
        .collect();
    let options = TextureOptions { wrap: Wrap::Repeat, ..Default::default() };
    let checks = Texture::from_rgba(&stage.device, "checks", [64, 64], &checks, false, options);
    let map = tsl::TextureRef::new(tsl::TextureKind::D2);
    stage.renderer.bind_texture(map, checks);

    let mut scene = Scene::new();
    let ball = Arc::new(Geometry::sphere(0.8, 48, 32));
    let bumpy = Material::standard(Color::hex(0xc0c0c0), 0.5, 0.2).with(|m| {
        m.color_node = Some(tsl::texture(map, tsl::uv()).xyz() * tsl::material_color());
        m.normal_node = Some(tsl::bump_map(map, tsl::uv(), 0.5));
    });
    let balls = [
        Material::standard(Color::hex(0xffffff), 0.05, 1.0),
        Material::standard(Color::hex(0xe0a92a), 0.35, 1.0),
        Material::standard(Color::hex(0x5d8fc4), 0.7, 0.0),
        bumpy,
    ];
    for (i, material) in balls.into_iter().enumerate() {
        scene.add(Object::mesh(ball.clone(), Arc::new(material)).at(Vec3::new(i as f32 * 1.75 - 2.6, 0.9, 0.0)));
    }
    let mut mirror = Mirror::default();
    let floor = Material::basic(Color::hex(0xffffff)).with(|m| {
        let at = tsl::vec2((1 - tsl::screen_uv().x(), tsl::screen_uv().y()));
        m.color_node = Some(tsl::texture(mirror.texture, at).xyz() * 0.6 + 0.02);
    });
    let floor = scene.add(Object {
        rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        ..Object::mesh(Arc::new(Geometry::plane(Vec2::splat(14.0), [1, 1])), Arc::new(floor))
    });
    let spark = Material::basic(Color::hex(0xff8020)).with(|m| {
        (m.transparent, m.depth_write, m.blending) = (true, false, Blending::Additive);
        m.view_position_node = Some(tsl::face_camera());
    });
    scene.add(Object {
        scale: Vec3::new(1.2, 0.5, 1.0),
        ..Object::mesh(Arc::new(Geometry::plane(Vec2::ONE, [1, 1])), Arc::new(spark)).at(Vec3::new(0.9, 2.2, 0.5))
    });

    let eye = camera(Vec3::new(0.4, 2.0, 7.0), Vec3::new(0.0, 0.7, 0.0));
    let behind = Mirror::camera(&eye, Vec3::ZERO, Vec3::Y).unwrap();
    assert!(Mirror::camera(&eye, Vec3::ZERO, -Vec3::Y).is_none(), "its back shows nothing");
    scene.get_mut(floor).unwrap().visible = false;
    loop {
        let target = mirror.target(&mut stage.renderer, [SIZE, SIZE]);
        if stage.renderer.render(&mut scene, &behind, &around, target).compiling == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    scene.get_mut(floor).unwrap().visible = true;
    let (image, _) = stage.draw(&mut scene, &eye, &around);
    image.save("room");
    image.compare_with_three(include_bytes!("room.png"), 0.0);
}

#[test]
fn a_whole_picture_is_tone_mapped_like_its_parts_and_veiled() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let plane = Arc::new(Geometry::plane(Vec2::splat(1.0), [1, 1]));
    for (bright, x) in [(2.5, -0.7), (0.3, 0.7)] {
        let material = Material::basic(Color::hex(0xffa040).scaled(bright));
        scene.add(Object::mesh(plane.clone(), Arc::new(material)).at(Vec3::new(x, 0.0, 0.0)));
    }
    let view = camera(Vec3::Z * 3.0, Vec3::ZERO);
    let parts = Environment { exposure: 1.05, ..Default::default() };
    let whole = Environment { whole: true, ..parts.clone() };
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1);
    let (a, _) = stage.draw(&mut scene, &view, &parts);
    let (b, _) = stage.draw(&mut scene, &view, &whole);
    for x in [-0.6, 0.6] {
        assert!(near(a.at(x, 0.0), b.at(x, 0.0)), "{:?} {:?}", a.at(x, 0.0), b.at(x, 0.0));
    }
    // Dark to the left of the middle, as light over the finished picture would be.
    let veil = Veil(|color, adds| {
        let dark = tsl::vec3(if adds { 0.0 } else { 0.02 });
        let lit = tsl::step(0.0, tsl::position_world().x());
        tsl::mix(dark + color * 0.25, color, lit)
    });
    let (c, _) = stage.draw(&mut scene, &view, &Environment { veil: Some(veil), ..whole });
    assert!(near(c.at(0.6, 0.0), b.at(0.6, 0.0)));
    assert!(c.at(-0.6, 0.0)[0] < b.at(-0.6, 0.0)[0] - 30, "{:?}", c.at(-0.6, 0.0));
}

#[test]
fn a_fragment_can_choose_its_depth_and_carry_its_own_opacity() {
    let mut stage = Stage::new();
    let camera = camera(Vec3::Z * 3.0, Vec3::ZERO);
    let square = Arc::new(Geometry::plane(Vec2::splat(4.0), [1, 1]));
    let mut scene = Scene::new();
    let plain = Material::basic(Color::hex(0xffffff)).with(|m| m.tone_mapped = false);
    scene.add(Object::mesh(square.clone(), Arc::new(plain)));
    // Behind the white square, but it says that its right half is in front of it.
    let glow = Material::basic(Color::WHITE).with(|m| {
        (m.transparent, m.depth_write, m.tone_mapped, m.encoded) = (true, false, false, true);
        m.blending = Blending::Premultiplied;
        m.color_node = Some(tsl::vec4([0.2, 0.0, 0.0, 0.5]));
        m.depth_node = Some(tsl::select(tsl::position_world().x().greater_than(0), 0.0, 1.0));
    });
    scene.add(Object::mesh(square, Arc::new(glow)).at(Vec3::Z * -1.0));
    let (image, _) = stage.draw(&mut scene, &camera, &Environment::default());
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1);
    assert!(near(image.at(-0.5, 0.0), [255; 3]), "{:?}", image.at(-0.5, 0.0));
    assert!(near(image.at(0.5, 0.0), [179, 128, 128]), "{:?}", image.at(0.5, 0.0));
}

/// A pane in front of a red wall shows the wall's light and how far off it is, and light of its own.
#[test]
fn a_surface_shows_what_is_behind_it() {
    let plane = Arc::new(Geometry::plane(Vec2::splat(1.0), [1, 1]));
    for (whole, samples) in [(true, 4), (true, 1), (false, 4)] {
        let mut stage = Stage::new();
        let format = GpuTextureFormat::Rgba8Unorm;
        stage.renderer = Renderer::new(&stage.device, RendererOptions { format, samples });
        let mut scene = Scene::new();
        let wall = Material::basic(Color::linear(0.5, 0.0, 0.0)).with(|m| m.tone_mapped = false);
        scene.add(Object { scale: Vec3::splat(3.0), ..Object::mesh(plane.clone(), Arc::new(wall)) });
        let pane = Material::standard(Color::BLACK, 1.0, 0.0).with(|m| {
            (m.transparent, m.depth_write, m.tone_mapped) = (true, false, false);
            let seen = tsl::texture(viewport_shared_texture(), tsl::screen_uv()).level(0).xyz();
            let deep = tsl::texture(viewport_depth_texture(), tsl::screen_uv()).level(0);
            let (near, far) = (tsl::camera_near(), tsl::camera_far());
            let away = near * far / (far - (far - near) * deep);
            // Three metres off, which is told in green.
            m.output_node = Some(tsl::vec3((seen.x(), away / 6, 0)) + outgoing_light() + direct_specular());
        });
        scene.add(Object {
            render_order: 2,
            scale: Vec3::splat(0.5),
            ..Object::mesh(plane.clone(), Arc::new(pane)).at(Vec3::Z)
        });
        let around = Environment { whole, ..Default::default() };
        let (image, stats) = stage.draw(&mut scene, &camera(Vec3::Z * 3.0, Vec3::ZERO), &around);
        assert_eq!(stats.draws, 2);
        let (pane, wall) = (image.at(0.0, 0.0), image.at(0.8, 0.0));
        println!("whole {whole}, {samples} samples: {pane:?} before {wall:?}");
        if whole {
            // The tone curve mixes channels, so only that both are there.
            assert!(pane[0] > 100 && pane[1] > 100 && wall[1] < pane[1], "{pane:?} {wall:?}");
        } else {
            // What the display showed is taken for light, and half of it is told as green.
            assert!((pane[1] - 188).abs() <= 1 && pane[0] > wall[0], "{pane:?} {wall:?}");
        }
    }
}

/// What is drawn at half the size looks as it would at the whole: up to the very edge of a post that stands before it,
/// and between what is drawn before and after it.
#[test]
fn half_the_size_looks_like_the_whole() {
    let plane = Arc::new(Geometry::plane(Vec2::splat(1.0), [1, 1]));
    for (whole, samples) in [(true, 4), (false, 1), (false, 4)] {
        let pictures = [false, true].map(|half_size| {
            let mut stage = Stage::new();
            let format = GpuTextureFormat::Rgba8Unorm;
            stage.renderer = Renderer::new(&stage.device, RendererOptions { format, samples });
            let mut scene = Scene::new();
            let post = Material::basic(Color::linear(0.0, 0.0, 0.3)).with(|m| m.tone_mapped = false);
            // Its edges are between the pixels of half the size.
            let scale = Vec3::new(0.31, 3.0, 1.0);
            scene.add(Object { scale, ..Object::mesh(plane.clone(), Arc::new(post)).at(Vec3::new(0.013, 0.0, 1.0)) });
            let mut add = |order, color: [f32; 4], x: f32, half_size| {
                let pane = Material::basic(Color::WHITE).with(|m| {
                    (m.transparent, m.depth_test, m.depth_write) = (true, false, false);
                    (m.tone_mapped, m.half_size, m.blending) = (false, half_size, Blending::Premultiplied);
                    let deep = tsl::texture(viewport_depth_texture(), tsl::screen_uv()).level(0);
                    let (near, far) = (tsl::camera_near(), tsl::camera_far());
                    let away = near * far / (far - (far - near) * deep);
                    m.color_node = Some(tsl::vec4(color) * tsl::select(away.greater_than(2.5), 1.0, 0.0));
                });
                let pane = Object::mesh(plane.clone(), Arc::new(pane)).at(Vec3::X * x);
                scene.add(Object { render_order: order, scale: Vec3::splat(1.2), ..pane });
            };
            add(1, [0.0, 0.3, 0.0, 0.5], -0.4, false);
            add(2, [0.4, 0.0, 0.0, 0.5], 0.0, half_size);
            add(3, [0.0, 0.0, 0.2, 0.7], 0.4, false);
            let around = Environment { whole, background: Color::linear(0.2, 0.2, 0.2), ..Default::default() };
            let (image, stats) = stage.draw(&mut scene, &camera(Vec3::Z * 3.0, Vec3::ZERO), &around);
            assert_eq!(stats.draws, 4);
            image
        });
        // Along a line through all of them, but for the last pixels of the pane itself.
        let mut colors = Vec::new();
        for i in 0..SIZE {
            let x = (i as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let [own, half] = pictures.each_ref().map(|own| own.at(x, 0.1));
            let off = own.iter().zip(half).map(|(a, b)| (a - b).abs()).max().unwrap();
            let edges = (1..3).any(|by| {
                [i.wrapping_sub(by), i + by].iter().any(|near| {
                    let near = (*near as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                    near.abs() < 1.0 && pictures[0].at(near, 0.1) != own
                })
            });
            if !edges {
                assert!(off <= 2, "whole {whole}, {samples} samples, at {x}: {own:?} and {half:?}");
                colors.push(own);
            }
        }
        colors.dedup();
        println!("whole {whole}, {samples} samples: {colors:?}");
        assert!(colors.len() >= 6, "{colors:?}");
    }
}

#[test]
fn a_mirror_blurs() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let plane = Arc::new(Geometry::plane(Vec2::new(1.0, 4.0), [1, 1]));
    let bright = Material::basic(Color::linear(1.0, 1.0, 1.0)).with(|m| m.tone_mapped = false);
    // Half of the view.
    scene.add(Object::mesh(plane, Arc::new(bright)).at(Vec3::X * 0.5));
    let mut mirror = Mirror::blurred(tsl::TextureRef::new(tsl::TextureKind::D2));
    let view = camera(Vec3::Z * 1.2071, Vec3::ZERO);
    loop {
        let target = mirror.target(&mut stage.renderer, [SIZE, SIZE]);
        let drawn = stage.renderer.render(&mut scene, &view, &Environment::default(), target).compiling == 0;
        if mirror.blur(&mut stage.renderer) && drawn {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let mut screen = Scene::new();
    let shows = Material::basic(Color::WHITE).with(|m| {
        m.tone_mapped = false;
        m.color_node = Some(tsl::texture(mirror.texture, tsl::screen_uv()).level(9).xyz());
    });
    let whole = Object::mesh(Arc::new(Geometry::plane(Vec2::splat(2.0), [1, 1])), Arc::new(shows));
    screen.add(whole);
    let (image, _) = stage.draw(&mut screen, &view, &Environment::default());
    // Half of the light, as the display encodes it.
    for x in [-0.5, 0.5] {
        assert!((image.at(x, 0.0)[0] - 188).abs() <= 2, "{:?}", image.at(x, 0.0));
    }
}

/// Two copies of a post with a bone at its foot and one halfway up, which bends in one of them.
#[test]
fn a_skin_bends_with_its_bones() {
    let mut stage = Stage::new();
    let shape = Geometry::cuboid(Vec3::new(0.3, 2.0, 0.3)).transformed(Mat4::from_translation(Vec3::Y));
    let AttributeData::F32(at) = &shape.attribute("position").unwrap().data else { unreachable!() };
    let upper = at.as_chunks::<3>().0.iter().map(|p| p[1] > 1.0);
    let joints = upper.flat_map(|upper| [f32::from(upper), 0.0, 0.0, 0.0]).collect();
    let weights = vec![[1.0, 0.0, 0.0, 0.0]; shape.vertex_count()].concat();
    let numbers = |own| Attribute::new(AttributeData::F32(own), 4);
    let shape = shape.with("skinIndex", numbers(joints)).with("skinWeight", numbers(weights));
    let bone = |name: &str, parent, y: f32| Bone {
        name: name.into(),
        parent,
        position: Vec3::Y * y,
        rotation: Quat::IDENTITY,
        inverse: Mat4::from_translation(Vec3::Y * -y),
    };
    let skeleton = Skeleton { bones: vec![bone("foot", None, 0.0), bone("top", Some(0), 1.0)] };
    let mut rows = Vec::new();
    for (x, bend) in [(-1.2, 0.0), (1.2, PI / 2.0)] {
        let pose = [(Vec3::ZERO, Quat::IDENTITY), (Vec3::Y, Quat::from_rotation_z(bend))];
        skeleton.pose(Mat4::from_translation(Vec3::X * x), &pose, &mut rows);
    }
    let bones = Storage::new(&stage.device, "bones", tsl::Ty::VEC4, 12);
    bones.write(&stage.device, rows.as_flattened());
    stage.renderer.bind_storage(&bones);
    let copies = Instances::new(2, [("firstBone", Attribute::new(AttributeData::F32(vec![0.0, 6.0]), 1))]);
    let near = Bounds { min: Vec3::splat(-3.0), max: Vec3::splat(3.0), center: Vec3::ZERO, radius: 6.0 };
    let four = |name| tsl::attribute(name, tsl::Ty::VEC4);
    let first = tsl::attribute("firstBone", tsl::Ty::FLOAT);
    let moved = tsl::skinning(bones.name, first, four("skinIndex"), four("skinWeight"));
    let red = Material::basic(Color::hex(0xff0000)).with(|m| (m.position_node, m.tone_mapped) = (Some(moved), false));
    let mut scene = Scene::new();
    let own = Object::mesh(Arc::new(shape), Arc::new(red));
    scene.add(Object { instances: Some(Arc::new(copies.within(near))), ..own });
    let eye = camera(Vec3::new(0.0, 1.0, 6.0), Vec3::Y);
    let (image, _) = stage.draw(&mut scene, &eye, &Environment { background: Color::BLACK, ..Default::default() });
    let shown = |x: f32, y: f32| image.at(x / 2.485, (y - 1.0) / 2.485)[0] > 200;
    assert!(shown(-1.2, 0.3) && shown(-1.2, 1.8), "one stands");
    // Its sides are straight from the ground to the end, which lies on its side.
    assert!(shown(0.7, 0.5) && shown(0.3, 0.9) && !shown(1.2, 1.0), "the other is bent");
}

/// Something that the player looks through goes on shading what is behind it.
#[test]
fn a_whole_shadow_ignores_what_is_cut_out() {
    let mut stage = Stage::new();
    let mut scene = Scene::new();
    let shadow = Shadow {
        map_size: [1024; 2],
        camera: Projection::Orthographic { left: -6.0, right: 6.0, top: 6.0, bottom: -6.0, near: 1.0, far: 30.0 },
        bias: 0.0,
        normal_bias: 0.02,
        radius: 1.0,
        intensity: 1.0,
    };
    let light = Light::Directional { color: Color::WHITE, intensity: 3.0, target: Vec3::ZERO, shadow: Some(shadow) };
    scene.add(Object::light(light).at(Vec3::new(8.0, 10.0, 0.0)));
    let ground = Material::standard(Color::hex(0x808080), 1.0, 0.0);
    let ground = Object::mesh(Arc::new(Geometry::cuboid(Vec3::new(20.0, 0.2, 20.0))), Arc::new(ground));
    scene.add(Object { receive_shadow: true, ..ground });
    let gone = tsl::attribute("gone", tsl::Ty::FLOAT);
    let mask = gone.less_than(0.5);
    let folded = tsl::select(gone.greater_than_equal(1), tsl::vec4((0, 0, 0, 1)), tsl::model_view_projection());
    let boxes = Instances::matrices(&[Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))]);
    boxes.update(|all| _ = all.insert("gone", Attribute::new(AttributeData::F32(vec![0.0]), 1)));
    let boxes = Arc::new(boxes);
    let red = |whole| {
        Material::basic(Color::hex(0xff0000)).with(|m| {
            (m.mask_node, m.vertex_node, m.whole_shadow) = (Some(mask), Some(folded), whole);
        })
    };
    let shape = Arc::new(Geometry::cuboid(Vec3::ONE * 1.5));
    let add = |scene: &mut Scene<_>, whole| {
        let own = Object::mesh(shape.clone(), Arc::new(red(whole)));
        scene.add(Object { instances: Some(boxes.clone()), cast_shadow: true, ..own })
    };
    let own = add(&mut scene, true);
    let eye = camera(Vec3::new(0.0, 8.0, 8.0), Vec3::ZERO);
    let around = Environment { background: Color::BLACK, ..Default::default() };
    let screen = |p: Vec3| {
        let clip = eye.projection.matrix() * eye.world.inverse() * p.extend(1.0);
        (clip.x / clip.w, clip.y / clip.w)
    };
    let look = |image: &Image, at: Vec3| {
        let (x, y) = screen(at);
        image.at(x, y)
    };
    let (top, shade) = (Vec3::new(0.0, 1.75, 0.0), Vec3::new(-1.2, 0.1, 0.0));
    let (image, _) = stage.draw(&mut scene, &eye, &around);
    let [r, g, _] = look(&image, top);
    assert!(r > 150 && g < 40, "it is seen: {r} {g}");
    let dark = look(&image, shade);
    boxes.update(|all| _ = all.insert("gone", Attribute::new(AttributeData::F32(vec![1.0]), 1)));
    let (image, _) = stage.draw(&mut scene, &eye, &around);
    let [r, g, _] = look(&image, top);
    assert!((r - g).abs() < 10, "it is gone: {r} {g}");
    assert_eq!(look(&image, shade), dark, "its shadow stays");
    boxes.update(|all| _ = all.insert("gone", Attribute::new(AttributeData::F32(vec![0.0]), 1)));
    scene.get_mut(own).unwrap().shadow_only = true;
    let (image, _) = stage.draw(&mut scene, &eye, &around);
    let [r, g, _] = look(&image, top);
    assert!((r - g).abs() < 10 && look(&image, shade) == dark, "nothing but its shadow");
    boxes.update(|all| _ = all.insert("gone", Attribute::new(AttributeData::F32(vec![1.0]), 1)));
    scene.remove(own);
    add(&mut scene, false);
    let (image, _) = stage.draw(&mut scene, &eye, &around);
    assert!(look(&image, shade)[0] > dark[0] + 60, "its shadow goes along");
}
