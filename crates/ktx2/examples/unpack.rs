//! Unpacks the pictures of glTF binaries, and says how long that took.

use std::time::Instant;
use three_ktx2::{Blocks, Picture};

fn main() {
    for path in std::env::args().skip(1) {
        let gltf = three_gltf::Gltf::read(&std::fs::read(&path).expect("a file")).expect("a model");
        println!("{path}: {:?}", gltf.materials.iter().map(|own| &own.name).collect::<Vec<_>>());
        for own in gltf.images.iter().filter(|own| own.kind == "image/ktx2") {
            for blocks in [Blocks::Bc7, Blocks::None] {
                let start = Instant::now();
                let picture = Picture::read(&own.data, blocks).expect("a picture");
                let took = start.elapsed();
                println!(
                    "  {} {:?} {:?}, {} levels, {took:?}",
                    own.name,
                    picture.size,
                    picture.format,
                    picture.levels.len()
                );
                if blocks == Blocks::None {
                    let pixels = u64::from(picture.size[0] * picture.size[1]);
                    let mean: [u64; 4] = std::array::from_fn(|c| {
                        picture.levels[0].iter().skip(c).step_by(4).map(|v| u64::from(*v)).sum::<u64>() / pixels
                    });
                    println!("    on average {mean:?}");
                }
            }
        }
    }
}
