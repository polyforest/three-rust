//! Compares with three.js itself, by what `make-fixtures.mjs` wrote.
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};
use three_core::*;

#[derive(Deserialize)]
struct Shape {
    position: Vec<f32>,
    normal: Vec<f32>,
    uv: Vec<f32>,
    index: Vec<u32>,
}
#[derive(Deserialize)]
struct Fixtures {
    geometries: HashMap<String, Shape>,
    child: Vec<f32>,
    projection: Vec<f32>,
    view: Vec<f32>,
    orthographic: Vec<f32>,
    color: Vec<f32>,
}
fn fixtures() -> Fixtures {
    serde_json::from_str(include_str!("fixtures.json")).unwrap()
}

#[track_caller]
fn close(what: &str, ours: &[f32], theirs: &[f32]) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!((a - b).abs() < 2e-6 * b.abs().max(1.0), "{what}[{i}]: {a} is not three's {b}");
    }
}

#[test]
fn shapes_match_vertex_for_vertex() {
    let theirs = fixtures().geometries;
    for (name, ours) in [
        ("box", Geometry::cuboid_segments(Vec3::new(1.0, 2.0, 3.0), [2, 1, 3])),
        ("plane", Geometry::plane(Vec2::new(2.0, 3.0), [2, 2])),
        ("sphere", Geometry::sphere(1.5, 8, 6)),
        ("cylinder", Geometry::cylinder(0.5, 1.0, 2.0, 7, 2)),
        ("cone", Geometry::cone(1.0, 2.0, 6)),
        ("torus", Geometry::torus(1.0, 0.3, 5, 7)),
    ] {
        let theirs = &theirs[name];
        for (attribute, theirs) in [("position", &theirs.position), ("normal", &theirs.normal), ("uv", &theirs.uv)] {
            let AttributeData::F32(ours) = &ours.attribute(attribute).unwrap().data else { panic!() };
            close(&format!("{name} {attribute}"), ours, theirs);
        }
        assert_eq!(**ours.index().unwrap(), theirs.index, "{name} index");
    }
}

#[test]
fn transforms_and_cameras_match() {
    let theirs = fixtures();
    let mut scene = Scene::<()>::new();
    let turn = |x, y, z| Quat::from_euler(EulerRot::XYZ, x, y, z);
    let parent = scene.add(Object {
        rotation: turn(0.3, -0.7, 1.1),
        scale: Vec3::new(2.0, 1.0, 0.5),
        ..Object::default().at(Vec3::new(1.0, 2.0, 3.0))
    });
    let child = scene
        .add_to(parent, Object { rotation: turn(-1.0, 0.2, 0.4), ..Object::default().at(Vec3::new(-4.0, 0.5, 2.0)) });
    scene.update_world();
    close("child", &scene.world_matrix(child).unwrap().to_cols_array(), &theirs.child);

    let camera = Projection::Perspective { fov: 50.0, aspect: 1.6, near: 0.1, far: 1000.0 };
    close("projection", &camera.matrix().to_cols_array(), &theirs.projection);
    let flat = Projection::Orthographic { left: -4.0, right: 3.0, top: 2.0, bottom: -1.0, near: 0.5, far: 50.0 };
    close("orthographic", &flat.matrix().to_cols_array(), &theirs.orthographic);
    close("color", &Color::hex(0x5d8fc4).to_array(), &theirs.color);

    let view = Mat4::from_cols_array(&theirs.view.try_into().unwrap());
    let frustum = Frustum::new(camera.matrix() * view);
    let ball = Geometry::sphere(1.0, 8, 6);
    let sees = |at: Vec3| frustum.sees(ball.bounds().unwrap(), &Mat4::from_translation(at));
    assert!(sees(Vec3::Y));
    assert!(!sees(Vec3::new(6.0, 8.0, 10.0)), "behind the camera");
    assert!(!sees(Vec3::new(40.0, 0.0, -40.0)), "off to the side");
}

#[test]
fn removing_an_object_takes_its_children_and_its_name() {
    let mut scene = Scene::new();
    let ball = Arc::new(Geometry::sphere(1.0, 8, 6));
    let parent = scene.add(Object::default());
    let child = scene.add_to(parent, Object::mesh(ball, ()));
    scene.remove(parent);
    assert!(scene.get(child).is_none());
    let reused = scene.add(Object::default());
    assert!(scene.get(parent).is_none() && scene.get(child).is_none() && scene.get(reused).is_some());
    let mut seen = 0;
    scene.visit(|_, _, _| seen += 1);
    assert_eq!(seen, 1);
}
