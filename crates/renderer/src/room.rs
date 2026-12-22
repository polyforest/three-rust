use crate::Material;
use std::sync::Arc;
use three_core::*;

/// three.js's RoomEnvironment: a plain lit room, for [`Renderer::prefilter`](crate::Renderer::prefilter)
/// to make a neutral environment of.
pub fn room_environment() -> Scene<Arc<Material>> {
    let mut scene = Scene::new();
    let room = scene.add(Object::default().at(Vec3::new(0.0, -3.5, 0.0)));
    let cube = Arc::new(Geometry::cuboid(Vec3::ONE));
    let lamp = Light::Point { color: Color::hex(0xffffff), intensity: 900.0, distance: 28.0, decay: 2.0 };
    scene.add_to(room, Object::light(lamp).at(Vec3::new(0.418, 16.199, 0.300)));
    let white = || Material::standard(Color::hex(0xffffff), 1.0, 0.0);
    let walls = Object {
        scale: Vec3::new(31.713, 28.305, 28.591),
        ..Object::mesh(cube.clone(), Arc::new(white().with(|m| m.side = crate::Side::Back)))
    };
    scene.add_to(room, walls.at(Vec3::new(-0.757, 13.219, 0.717)));
    let boxes = [
        ([-10.906, 2.009, 1.846], -0.195, [2.328, 7.905, 4.651]),
        ([-5.607, -0.754, -0.758], 0.994, [1.970, 1.534, 3.955]),
        ([6.167, 0.857, 7.803], 0.561, [3.927, 6.285, 3.687]),
        ([-2.017, 0.018, 6.124], 0.333, [2.002, 4.566, 2.064]),
        ([2.291, -0.756, -2.621], -0.286, [1.546, 1.552, 1.496]),
        ([-2.193, -0.369, -5.547], 0.516, [3.875, 3.487, 2.986]),
    ]
    .map(|(at, turn, size): ([f32; 3], f32, [f32; 3])| {
        Mat4::from_scale_rotation_translation(size.into(), Quat::from_rotation_y(turn), at.into())
    });
    let boxes = Object {
        instances: Some(Arc::new(Instances::matrices(&boxes))),
        frustum_culled: false,
        ..Object::mesh(cube.clone(), Arc::new(white()))
    };
    scene.add_to(room, boxes);
    for (light, at, size) in [
        (50.0, [-16.116, 14.37, 8.208], [0.1, 2.428, 2.739]),
        (50.0, [-16.109, 18.021, -8.207], [0.1, 2.425, 2.751]),
        (17.0, [14.904, 12.198, -1.832], [0.15, 4.265, 6.331]),
        (43.0, [-0.462, 8.89, 14.520], [4.38, 5.441, 0.088]),
        (20.0, [3.235, 11.486, -12.541], [2.5, 2.0, 0.1]),
        (100.0, [0.0, 20.0, 0.0], [1.0, 0.1, 1.0]),
    ] {
        let glowing = Material::basic(Color::hex(0xffffff).scaled(light));
        let panel = Object { scale: Vec3::from(size), ..Object::mesh(cube.clone(), Arc::new(glowing)) };
        scene.add_to(room, panel.at(Vec3::from(at)));
    }
    scene
}
