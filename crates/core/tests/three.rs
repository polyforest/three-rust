//! Compares with three.js itself, by what `make-fixtures.mjs` wrote.
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};
use three_core::*;

#[derive(Deserialize)]
struct Shape {
    position: Vec<f32>,
    normal: Vec<f32>,
    uv: Vec<f32>,
    index: Option<Vec<u32>>,
}
#[derive(Deserialize)]
struct Fixtures {
    geometries: HashMap<String, Shape>,
    welded: Shape,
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

fn area(triangles: &[f32]) -> f32 {
    let corner = |t: &[f32; 9], i: usize| Vec3::new(t[i], t[i + 1], t[i + 2]);
    let triangles = triangles.as_chunks::<9>().0.iter();
    triangles.map(|t| (corner(t, 3) - corner(t, 0)).cross(corner(t, 6) - corner(t, 0)).length() / 2.0).sum()
}

#[test]
fn shapes_match_vertex_for_vertex() {
    let theirs = fixtures().geometries;
    let hole = Outline::new([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]).close();
    let plate = Outline::new([[-3.0, -2.0], [2.0, -2.0], [3.0, -1.0], [3.0, 2.0]])
        .quadratic_to([0.0, 3.0], [-3.0, 2.0], 4)
        .close()
        .hole(hole);
    let cut = Extrusion { depth: 2.0, bevel_size: 0.1, bevel_thickness: 0.3, bevel_segments: 2 };
    let bend = [[-8.0, 8.0, 3.0], [-6.0, 3.6, 2.0], [-4.6, 4.2, 1.7], [-4.0, 9.0, 1.0]];
    let profile = [[0.0, -0.2], [0.9, -0.2], [1.0, 0.1], [0.5, 0.1], [0.0, 0.0]];
    for (name, ours) in [
        ("box", Geometry::cuboid_segments(Vec3::new(1.0, 2.0, 3.0), [2, 1, 3])),
        ("plane", Geometry::plane(Vec2::new(2.0, 3.0), [2, 2])),
        ("sphere", Geometry::sphere(1.5, 8, 6)),
        ("cylinder", Geometry::cylinder(0.5, 1.0, 2.0, 7, 2)),
        ("cone", Geometry::cone(1.0, 2.0, 6)),
        ("openCylinder", Geometry::open_cylinder(0.15, 1.9, 6.9, 8, 1)),
        ("roundedBox", Geometry::rounded_cuboid(Vec3::new(1.0, 2.0, 3.0), 2, 0.2)),
        ("extrusion", Geometry::extrude(&plate, cut)),
        ("tube", Geometry::tube(&Curve::new(bend.map(Vec3::from)), 12, 0.05, 6)),
        ("lathe", Geometry::lathe(&profile, 7).transformed(Mat4::from_rotation_x(1.0))),
        ("ring", Geometry::ring(0.7, 0.9, 5, -0.9, 1.9)),
        ("circle", Geometry::circle(0.5, 7)),
        ("icosahedron", Geometry::icosahedron(0.3, 0)),
        ("ball", Geometry::icosahedron(1.0, 2)),
        ("torus", Geometry::torus(1.0, 0.3, 5, 7)),
    ] {
        let theirs = &theirs[name];
        let theirs_vertices = theirs.position.len() / 3;
        for (attribute, theirs) in [("position", &theirs.position), ("normal", &theirs.normal), ("uv", &theirs.uv)] {
            let AttributeData::F32(ours) = &ours.attribute(attribute).unwrap().data else { panic!() };
            if name == "extrusion" {
                // Its flat ends may be cut into other triangles, as long as they cover the same.
                let caps = 24 * 3 * ours.len() / theirs_vertices;
                close(&format!("{name} {attribute}"), &ours[caps..], &theirs[caps..]);
                if attribute == "position" {
                    assert!((area(&ours[..caps]) - area(&theirs[..caps])).abs() < 1e-3, "the ends' area");
                }
                continue;
            }
            close(&format!("{name} {attribute}"), ours, theirs);
        }
        assert_eq!(ours.index().map(|i| (**i).clone()), theirs.index, "{name} index");
    }
}

#[test]
fn a_welded_shape_is_smooth() {
    let theirs = fixtures().welded;
    let ours = Geometry::icosahedron(1.0, 1).transformed(Mat4::from_scale(Vec3::new(1.0, 0.4, 2.0)));
    let ours = ours.welded().with_normals();
    for (name, theirs) in [("position", &theirs.position), ("normal", &theirs.normal)] {
        let AttributeData::F32(ours) = &ours.attribute(name).unwrap().data else { panic!() };
        close(name, ours, theirs);
    }
    assert_eq!(ours.index().map(|i| (**i).clone()), theirs.index);
}

#[test]
fn copies_are_seen_where_they_stand() {
    let ball = Geometry::sphere(1.0, 8, 6);
    let copies = [Vec3::new(-10.0, 0.0, 0.0), Vec3::new(30.0, 0.0, 0.0)].map(Mat4::from_translation);
    let own = ball.bounds().unwrap().of_copies(&copies).unwrap();
    assert!((own.center.x - 10.0).abs() < 1e-4 && own.radius >= 21.0 && own.radius < 22.0, "{own:?}");
    assert_eq!(ball.bounds().unwrap().of_copies(&[]), None);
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

#[test]
fn a_moved_parent_moves_its_children_at_once() {
    let mut scene = Scene::<()>::new();
    let parent = scene.add(Object::default());
    let child = scene.add_to(parent, Object::default().at(Vec3::X));
    scene.update_world();
    scene.get_mut(parent).unwrap().position = Vec3::Y;
    let place = |matrix: Option<Mat4>| matrix.unwrap().transform_point3(Vec3::ZERO);
    assert_eq!(place(scene.world_matrix(child)), Vec3::X);
    assert_eq!(place(scene.current_matrix(child)), Vec3::new(1.0, 1.0, 0.0));
}

#[test]
fn painted_shapes_keep_their_form() {
    let shape = Geometry::cuboid(Vec3::ONE);
    let painted = shape.painted(Color::hex(0xff0000));
    assert_eq!(painted.attribute("position"), shape.attribute("position"));
    assert!(painted.attribute("uv").is_none());
    let AttributeData::F32(colors) = &painted.attribute("color").unwrap().data else { panic!() };
    assert_eq!(colors[..4], [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn a_ray_meets_the_near_side_and_nothing_from_within() {
    let ball = Geometry::sphere(1.0, 64, 32);
    let ray = |origin, direction| ball.hit(&Ray { origin, direction });
    let hit = ray(Vec3::new(0.1, 5.0, 0.05), Vec3::NEG_Y).unwrap();
    assert!((hit.point.length() - 1.0).abs() < 0.01 && hit.normal.y > 0.95);
    assert!((hit.distance - (5.0 - hit.point.y)).abs() < 1e-5);
    assert!(ray(Vec3::new(0.1, 5.0, 0.05), Vec3::Y).is_none());
    assert!(ray(Vec3::new(0.1, 0.0, 0.05), Vec3::Y).is_none(), "only from outside");
    assert!(ray(Vec3::new(1.1, 5.0, 0.0), Vec3::NEG_Y).is_none());

    let corners = [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y];
    let meets = |x, y| Ray { origin: Vec3::new(x, y, 3.0), direction: Vec3::NEG_Z }.meets(corners).is_some();
    assert!(meets(0.1, 0.1) && meets(1.7, 0.1) && meets(0.1, 0.9));
    assert!(!meets(-0.1, 0.1) && !meets(0.1, -0.1) && !meets(-0.1, -0.1) && !meets(1.7, 0.2));
}

#[test]
fn a_decal_covers_what_its_box_holds() {
    let plate = Geometry::cuboid(Vec3::new(4.0, 4.0, 1.0));
    let turn = Quat::from_rotation_z(0.7);
    let patch = plate.decal(Vec3::new(0.2, 0.1, 0.5), turn, Vec3::new(2.0, 1.0, 0.4));
    let area: f32 = patch.triangles().map(|[a, b, c]| (b - a).cross(c - a).length() / 2.0).sum();
    assert!((area - 2.0).abs() < 1e-4, "{area}");
    assert!(patch.triangles().all(|[a, b, c]| (b - a).cross(c - a).z > -1e-6));
    let AttributeData::F32(uv) = &patch.attribute("uv").unwrap().data else { panic!() };
    assert!(uv.iter().all(|v| (-1e-5..=1.00001).contains(v)));
    let bounds = patch.bounds().unwrap();
    assert!((bounds.center - Vec3::new(0.2, 0.1, 0.5)).length() < 1e-4);
    assert_eq!(plate.decal(Vec3::splat(9.0), turn, Vec3::ONE).vertex_count(), 0);
}

#[test]
fn an_object_stays_put_as_it_changes_hands() {
    let mut scene = Scene::<()>::new();
    let turned = Object { rotation: Quat::from_rotation_y(0.4), scale: Vec3::splat(2.0), ..Object::default() };
    let parent = scene.add(turned.at(Vec3::Y));
    let flipped =
        Object { rotation: Quat::from_rotation_x(0.3), scale: Vec3::new(1.0, -1.0, 1.0), ..Object::default() };
    let child = scene.add_to(parent, flipped.at(Vec3::X));
    let other = scene.add(Object::default().at(Vec3::Z));
    let before = scene.current_matrix(child).unwrap();
    for next in [Some(other), None, Some(parent)] {
        scene.attach(child, next);
        assert!(scene.current_matrix(child).unwrap().abs_diff_eq(before, 1e-5));
    }
    scene.attach(child, None);
    scene.remove(parent);
    assert!(scene.get(child).is_some());
}

#[test]
fn a_part_shares_all_but_its_bounds() {
    let whole = Geometry::new(
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9.0, 9.0, 9.0],
        vec![],
        vec![],
        Some(vec![0, 1, 2, 1, 3, 2]),
    );
    let part = whole.part(0..3);
    assert_ne!(part.id(), whole.id());
    assert!(std::sync::Arc::ptr_eq(part.index().unwrap(), whole.index().unwrap()));
    assert_eq!((part.drawn(), whole.drawn()), (Some(0..3), Some(0..6)));
    assert_eq!(part.bounds().unwrap().max, Vec3::new(1.0, 1.0, 0.0));
    assert_eq!(whole.bounds().unwrap().max, Vec3::splat(9.0));
    // What is made of it is of its own triangles alone.
    assert_eq!(Geometry::merged(&[part]).index().unwrap().len(), 3);
}
