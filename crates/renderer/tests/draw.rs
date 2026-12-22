//! Draws on the machine's real GPU and reads the pixels back.
use std::sync::Arc;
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
        let target = Target { view: &view, width: SIZE, height: SIZE };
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
    /// Against `reference.png`, which three.js drew. Edges differ a little: three.js blends them
    /// before the tone curve. The background isn't compared, as three.js tone maps it.
    fn compare_with_three(&self) {
        let mut reader = png::Decoder::new(std::io::Cursor::new(include_bytes!("reference.png"))).read_info().unwrap();
        let mut theirs = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut theirs).unwrap();
        assert_eq!((info.width, info.height), (SIZE, SIZE));
        let step = info.color_type.samples();
        let (mut off, mut total, mut count) = (0, 0u64, 0);
        // Below the horizon.
        for i in (SIZE * SIZE * 2 / 5) as usize..(SIZE * SIZE) as usize {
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
    let (image, stats) = stage.draw(&mut scene, &camera(Vec3::Z * 3.0, Vec3::ZERO), &around);
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1);
    assert!(near(image.at(0.0, 0.0), [0x5d, 0x8f, 0xc4]), "{:?}", image.at(0.0, 0.0));
    assert!(near(image.at(0.9, 0.9), [0x20, 0x40, 0x60]), "{:?}", image.at(0.9, 0.9));
    assert_eq!((stats.draws, stats.triangles), (1, 2));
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
        fog: Some(Fog { color: Color::hex(0xb8c8d8), near: 12.0, far: 40.0 }),
        exposure: 1.05,
    };
    let eye = camera(Vec3::new(0.5, 4.0, 9.0), Vec3::new(0.0, 0.8, 0.0));
    // Without fog, which mixes in after the tone curve here and before it in three.js.
    let (plain, _) = stage.draw(&mut scene, &eye, &Environment { fog: None, ..around });
    plain.save("plain");
    plain.compare_with_three();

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
